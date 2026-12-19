package com.freedomfighter.readers.speech.share

import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

/**
 * One resumable download, for every model: what an interrupted attempt already brought down is
 * kept in `<target>.part` and asked for again with a Range header, because a download of
 * hundreds of megabytes over a phone connection gets cut, and one that always restarts from zero
 * is one that never finishes. Only a complete file is renamed into place.
 */
object Download {
    fun fetch(url: String, target: File, onProgress: (Int) -> Unit, cancelled: () -> Boolean) =
        fetchAny(listOf(url), target, onProgress, cancelled)

    /**
     * Tries each mirror URL in [urls] in order until one succeeds or [cancelled] becomes true.
     * Because all mirrors serve the byte-identical model file and error responses (>= 400) never
     * touch `<target>.part`, an interrupted download from one mirror can even resume from the next.
     */
    fun fetchAny(urls: List<String>, target: File, onProgress: (Int) -> Unit, cancelled: () -> Boolean) {
        require(urls.isNotEmpty()) { "no download URLs configured" }
        val tmp = File(target.parentFile, target.name + ".part")
        var lastError: Exception? = null
        for (url in urls) {
            if (cancelled()) return
            try {
                fetchOnce(url, target, tmp, allowResume = true, onProgress, cancelled)
                return
            } catch (e: Exception) {
                if (cancelled()) return
                lastError = e
            }
        }
        throw (lastError ?: IllegalStateException("download failed"))
    }

    private fun openWithRedirects(url: String, range: Long, hops: Int = 0): HttpURLConnection {
        val c = URL(url).openConnection() as HttpURLConnection
        c.instanceFollowRedirects = false
        c.connectTimeout = 20_000
        c.readTimeout = 60_000
        c.setRequestProperty("User-Agent", "readers-speech")
        if (range > 0) c.setRequestProperty("Range", "bytes=$range-")
        val code = c.responseCode
        if (code in 301..308 && hops < 6) {
            val loc = c.getHeaderField("Location")
            if (!loc.isNullOrBlank()) {
                val nextUrl = URL(URL(url), loc).toString()
                c.disconnect()
                return openWithRedirects(nextUrl, range, hops + 1)
            }
        }
        return c
    }

    private fun fetchOnce(
        url: String,
        target: File,
        tmp: File,
        allowResume: Boolean,
        onProgress: (Int) -> Unit,
        cancelled: () -> Boolean,
    ) {
        var have = if (allowResume && tmp.exists()) tmp.length() else 0L
        val c = openWithRedirects(url, have)
        try {
            val code = c.responseCode
            if (code == 416 && have > 0) {
                val range = c.getHeaderField("Content-Range").orEmpty()
                val remoteTotal = range.substringAfterLast('/', "").trim().toLongOrNull() ?: -1L
                if (remoteTotal > 0L && have == remoteTotal) {
                    onProgress(100)
                    finishRename(tmp, target)
                    return
                }
                tmp.delete()
                c.disconnect()
                fetchOnce(url, target, tmp, allowResume = false, onProgress, cancelled)
                return
            }
            if (code >= 400) throw IllegalStateException("download: HTTP $code")
            // 206: the server picks up where we stopped. Anything else means it sent the whole file
            // again, so what is already on disk is worthless and the part starts over.
            val resuming = code == 206
            if (!resuming) have = 0L
            val total = c.contentLengthLong.let { if (it > 0) it + have else -1L }
            var done = have
            c.inputStream.use { i ->
                FileOutputStream(tmp, resuming).use { o ->
                    val buf = ByteArray(512 * 1024); var last = -1
                    while (true) {
                        if (cancelled()) return
                        val n = i.read(buf); if (n < 0) break
                        o.write(buf, 0, n); done += n
                        val pct = if (total > 0) (done * 100 / total).toInt() else 0
                        if (pct != last) { last = pct; onProgress(pct) }
                    }
                    o.flush()
                    runCatching { o.fd.sync() }
                }
            }
            if (total > 0 && done != total) throw IllegalStateException("download cut short")
            finishRename(tmp, target)
        } finally {
            c.disconnect()
        }
    }

    private fun finishRename(tmp: File, target: File) {
        if (!tmp.renameTo(target)) {
            target.delete()
            check(tmp.renameTo(target)) { "cannot move ${tmp.name} into place" }
        }
    }

    /** Bytes an interrupted attempt already brought down. */
    fun partBytes(target: File): Long = File(target.parentFile, target.name + ".part").let { if (it.exists()) it.length() else 0L }
}
