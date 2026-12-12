package com.freedomfighter.readers.speech.share

import com.freedomfighter.readers.speech.whisper.Models
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.ServerSocket
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger

class DownloadTest {
    private fun serve(payload: ByteArray, requests: AtomicInteger): Pair<ServerSocket, Thread> {
        val ss = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        val t = Thread {
            while (!ss.isClosed) {
                val sock = try { ss.accept() } catch (_: Exception) { break }
                sock.use { s ->
                    requests.incrementAndGet()
                    val r = BufferedReader(InputStreamReader(s.getInputStream(), Charsets.US_ASCII))
                    var range: String? = null
                    while (true) {
                        val line = r.readLine() ?: break
                        if (line.isEmpty()) break
                        if (line.startsWith("Range:", ignoreCase = true)) range = line.substringAfter(':').trim()
                    }
                    val out = s.getOutputStream()
                    val start = range?.removePrefix("bytes=")?.removeSuffix("-")?.toIntOrNull()
                    if (start != null && start >= payload.size) {
                        val head = "HTTP/1.1 416 Range Not Satisfiable\r\n" +
                            "Content-Range: bytes */${payload.size}\r\n" +
                            "Content-Length: 0\r\nConnection: close\r\n\r\n"
                        out.write(head.toByteArray(Charsets.US_ASCII))
                    } else if (start != null && start > 0) {
                        val rem = payload.size - start
                        val head = "HTTP/1.1 206 Partial Content\r\n" +
                            "Content-Range: bytes $start-${payload.size - 1}/${payload.size}\r\n" +
                            "Content-Length: $rem\r\nConnection: close\r\n\r\n"
                        out.write(head.toByteArray(Charsets.US_ASCII))
                        out.write(payload, start, rem)
                    } else {
                        val head = "HTTP/1.1 200 OK\r\n" +
                            "Content-Length: ${payload.size}\r\nConnection: close\r\n\r\n"
                        out.write(head.toByteArray(Charsets.US_ASCII))
                        out.write(payload)
                    }
                    out.flush()
                }
            }
        }.apply { isDaemon = true; start() }
        return ss to t
    }

    @Test fun recoversFrom416WhenPartAlreadyComplete() {
        val payload = ByteArray(4096) { (it * 31).toByte() }
        val requests = AtomicInteger(0)
        val (ss, _) = serve(payload, requests)
        val dir = Files.createTempDirectory("dl416-done").toFile()
        try {
            val target = java.io.File(dir, "model.bin")
            val part = java.io.File(dir, "model.bin.part")
            part.writeBytes(payload)
            Download.fetch("http://127.0.0.1:${ss.localPort}/model.bin", target, {}, { false })
            assertEquals(1, requests.get())
            assertFalse(part.exists())
            assertTrue(target.isFile)
            assertArrayEquals(payload, target.readBytes())
        } finally {
            ss.close()
            dir.deleteRecursively()
        }
    }

    @Test fun restartsCleanlyFrom416WhenPartIsStale() {
        val payload = ByteArray(2048) { (it * 7).toByte() }
        val requests = AtomicInteger(0)
        val (ss, _) = serve(payload, requests)
        val dir = Files.createTempDirectory("dl416-stale").toFile()
        try {
            val target = java.io.File(dir, "model.bin")
            val part = java.io.File(dir, "model.bin.part")
            part.writeBytes(ByteArray(3000) { 1 })
            Download.fetch("http://127.0.0.1:${ss.localPort}/model.bin", target, {}, { false })
            assertEquals(2, requests.get())
            assertFalse(part.exists())
            assertArrayEquals(payload, target.readBytes())
        } finally {
            ss.close()
            dir.deleteRecursively()
        }
    }

    @Test fun modelMinBytesRejectsTruncatedFiles() {
        assertTrue(Models.minBytes(Models.NORMAL) in 150_000_000L..190_000_000L)
        assertTrue(Models.minBytes(Models.HIGH) in 500_000_000L..574_000_000L)
    }
}
