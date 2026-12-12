package com.freedomfighter.readers.speech.audio

import android.media.AudioFormat
import org.junit.Assert.assertEquals
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class PcmTest {
    @Test fun decodes24BitPackedSignedAndStereo() {
        // Frame 0: +4194304 (+0.5) L, +4194304 (+0.5) R -> +0.5
        // Frame 1: -4194304 (-0.5) L, +0 (0.0) R -> -0.25
        val raw = byteArrayOf(
            0x00, 0x00, 0x40,
            0x00, 0x00, 0x40,
            0x00, 0x00, 0xC0.toByte(),
            0x00, 0x00, 0x00,
        )
        val out = FloatList(8)
        val frames = appendPcmSamples(ByteBuffer.wrap(raw), AudioFormat.ENCODING_PCM_24BIT_PACKED, 2, out)
        assertEquals(2, frames)
        val arr = out.toArray()
        assertEquals(0.5f, arr[0], 1e-5f)
        assertEquals(-0.25f, arr[1], 1e-5f)
    }

    @Test fun decodes32Bit8Bit16BitAndFloat() {
        val b32 = ByteBuffer.allocate(8).order(ByteOrder.nativeOrder())
            .putInt(1_073_741_824).putInt(-1_073_741_824)
        b32.flip()
        val o32 = FloatList(4)
        assertEquals(2, appendPcmSamples(b32, AudioFormat.ENCODING_PCM_32BIT, 1, o32))
        assertEquals(0.5f, o32.toArray()[0], 1e-5f)
        assertEquals(-0.5f, o32.toArray()[1], 1e-5f)

        val b8 = ByteBuffer.wrap(byteArrayOf(128.toByte(), 255.toByte(), 0))
        val o8 = FloatList(4)
        assertEquals(3, appendPcmSamples(b8, AudioFormat.ENCODING_PCM_8BIT, 1, o8))
        assertEquals(0f, o8.toArray()[0], 1e-5f)
        assertEquals(127f / 128f, o8.toArray()[1], 1e-5f)
        assertEquals(-1f, o8.toArray()[2], 1e-5f)

        val b16 = ByteBuffer.allocate(4).order(ByteOrder.nativeOrder())
            .putShort(16384).putShort(-16384)
        b16.flip()
        val o16 = FloatList(4)
        assertEquals(2, appendPcmSamples(b16, AudioFormat.ENCODING_PCM_16BIT, 0, o16))
        assertEquals(0.5f, o16.toArray()[0], 1e-5f)
        assertEquals(-0.5f, o16.toArray()[1], 1e-5f)

        val bf = ByteBuffer.allocate(8).order(ByteOrder.nativeOrder())
            .putFloat(0.75f).putFloat(-0.25f)
        bf.flip()
        val of = FloatList(4)
        assertEquals(1, appendPcmSamples(bf, AudioFormat.ENCODING_PCM_FLOAT, 2, of))
        assertEquals(0.25f, of.toArray()[0], 1e-5f)
    }
}
