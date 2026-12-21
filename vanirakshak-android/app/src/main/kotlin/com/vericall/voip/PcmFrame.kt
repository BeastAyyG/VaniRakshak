package com.vericall.voip

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Where the samples that reach the scorer came from. This is a sender CLAIM
 * carried in the frame header; the receiver cannot verify it.
 *
 * VERIFIED_RECEIVED_MEDIA is declared so the contract has a name for the
 * future decoded-receiver tap, but NOTHING in this build produces it: the
 * pinned com.dafruits WebRTC 123.0.0 Java API exposes no decoded remote PCM
 * hook (see docs/voip/received-audio-evidence.md).
 */
enum class AudioOrigin(val wire: Int) {
    /** Sender's own WebRTC microphone capture, relayed over the data channel. */
    LIVE_MIC(1),
    /** Sender replaced the mic with a WAV/TTS test feeder. Never a call claim. */
    TEST_FEEDER(2),
    /** Reserved: decoded received media. Not producible with the pinned SDK. */
    VERIFIED_RECEIVED_MEDIA(3);

    companion object {
        fun fromWire(v: Int): AudioOrigin? = values().firstOrNull { it.wire == v }
    }
}

/**
 * One framed PCM chunk on the "voip-pcm" data channel.
 *
 * Header (little endian, 36 bytes) then int16 LE samples:
 *  0  magic "VRPF" | 4 version | 5 origin | 6 flags | 7 reserved
 *  8  generation u32 | 12 seq u32 | 16 startSample u64 | 24 senderMonoMs u64
 *  32 sampleCount u32
 *
 * generation: stream generation, bumped on every replacement/unmute.
 * seq: per generation, starts at 0, +1 per frame (mute frames included).
 * startSample: index of the first sample within the generation (16 kHz mono).
 * senderMonoMs: sender's monotonic clock; only differences are meaningful.
 */
class PcmFrame(
    val origin: AudioOrigin,
    val muted: Boolean,
    val generation: Long,
    val seq: Long,
    val startSample: Long,
    val senderMonoMs: Long,
    val samples: ShortArray
) {
    val endSample: Long get() = startSample + samples.size
}

sealed class DecodedPayload {
    data class Framed(val frame: PcmFrame) : DecodedPayload()
    /** Even-length bytes with no valid header: old peer, or an unrelated sender. */
    data class Unframed(val sampleCount: Int) : DecodedPayload()
    data class Malformed(val reason: String) : DecodedPayload()
}

object PcmFrameCodec {
    const val VERSION = 1
    const val HEADER_BYTES = 36
    private val MAGIC = byteArrayOf('V'.code.toByte(), 'R'.code.toByte(), 'P'.code.toByte(), 'F'.code.toByte())
    private const val FLAG_MUTED = 1
    private const val U32 = 0xFFFFFFFFL

    fun encode(f: PcmFrame): ByteArray {
        val buf = ByteBuffer.allocate(HEADER_BYTES + f.samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(MAGIC).put(VERSION.toByte()).put(f.origin.wire.toByte())
            .put((if (f.muted) FLAG_MUTED else 0).toByte()).put(0)
        buf.putInt((f.generation and U32).toInt()).putInt((f.seq and U32).toInt())
        buf.putLong(f.startSample).putLong(f.senderMonoMs).putInt(f.samples.size)
        buf.asShortBuffer().put(f.samples)
        return buf.array()
    }

    fun decode(bytes: ByteArray): DecodedPayload {
        val hasMagic = bytes.size >= 4 && (0 until 4).all { bytes[it] == MAGIC[it] }
        if (!hasMagic) {
            return if (bytes.size % 2 == 0) DecodedPayload.Unframed(bytes.size / 2)
            else DecodedPayload.Malformed("odd_length")
        }
        if (bytes.size < HEADER_BYTES) return DecodedPayload.Malformed("short_header")
        val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val version = bytes[4].toInt()
        if (version != VERSION) return DecodedPayload.Malformed("version_$version")
        val origin = AudioOrigin.fromWire(bytes[5].toInt() and 0xFF)
            ?: return DecodedPayload.Malformed("origin")
        val flags = bytes[6].toInt()
        val gen = b.getInt(8).toLong() and U32
        val seq = b.getInt(12).toLong() and U32
        val start = b.getLong(16)
        val mono = b.getLong(24)
        val n = b.getInt(32)
        if (n < 0 || bytes.size.toLong() != HEADER_BYTES + n.toLong() * 2) return DecodedPayload.Malformed("length")
        if (start < 0 || mono < 0) return DecodedPayload.Malformed("negative_field")
        val samples = ShortArray(n)
        b.position(HEADER_BYTES)
        b.asShortBuffer().get(samples)
        return DecodedPayload.Framed(
            PcmFrame(origin, flags and FLAG_MUTED != 0, gen, seq, start, mono, samples)
        )
    }
}

/** Sender side: stamps frames. Not thread safe; callers hold their own lock. */
class PcmFrameSequencer(private val initialGeneration: Long = 1) {
    private var generation = initialGeneration
    private var seq = 0L
    private var nextSample = 0L

    val currentGeneration: Long get() = generation

    /** Start a new stream generation (replacement, unmute, new channel). */
    fun newGeneration() {
        generation += 1
        seq = 0
        nextSample = 0
    }

    fun next(origin: AudioOrigin, samples: ShortArray, nowMonoMs: Long): PcmFrame {
        val f = PcmFrame(origin, false, generation, seq, nextSample, nowMonoMs, samples)
        seq += 1
        nextSample += samples.size
        return f
    }

    /** Header-only marker telling the receiver the sender is muted. */
    fun mutedMarker(origin: AudioOrigin, nowMonoMs: Long): PcmFrame {
        val f = PcmFrame(origin, true, generation, seq, nextSample, nowMonoMs, ShortArray(0))
        seq += 1
        return f
    }
}
