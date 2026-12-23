package com.pico.spatial.ml.sample.facelandmarker

import java.io.BufferedWriter
import java.io.File

/**
 * Numbers-only flight recorder for one tracking session (0.3.14): every measured face pose with the
 * headset pose it was registered with. No image data. The file is rewritten at each session start
 * (the previous session is kept as headlab-track.1.csv) and is what filter tuning is done from
 * after a wearing test.
 *
 * Columns: capture s, readback s, full(1)/early(0), time offset s, headset pose rows (12),
 * measured face pose in Stage rows (12), face point in the camera frame (3), ROI (4),
 * presented face pose rows (12), wearer head rate rad/s, distance factor applied to the measured
 * pose (0.3.15), two-camera distance in metres when one was accepted just before this frame (else 0).
 */
class TrackRecorder(private val file: File) {
    private var writer: BufferedWriter? = null
    private var lines = 0

    @Synchronized fun open() {
        close()
        // A session worth keeping (about 10 s of tracking) survives the next start as *.1.csv, so
        // stopping and restarting tracking after a wearing test does not wipe the data.
        runCatching {
            if (file.length() > KEEP_BYTES) {
                val kept = File(file.parentFile, file.nameWithoutExtension + ".1.csv")
                kept.delete(); file.renameTo(kept)
            }
        }
        writer = runCatching { file.bufferedWriter() }.getOrNull()
        runCatching { writer?.apply { write("# headlab-track v2 0.3.16: capture,readback,full,offset,head[12],measured[12],camera[3],roi[4],presented[12],viewer_rate,depth_scale,stereo_m"); newLine(); flush() } }
        lines = 0
    }

    @Synchronized fun add(
        capture: Double, readback: Double, full: Boolean, offset: Double,
        head: FloatArray, measured: FloatArray, camera: DoubleArray, roi: FloatArray, presented: FloatArray, viewerRate: Double,
        depthScale: Double = 1.0, stereoDepth: Double = 0.0,
    ) {
        val w = writer ?: return
        if (lines >= MAX_LINES || head.size < 12 || measured.size < 12 || presented.size < 12) return
        val line = StringBuilder(640)
        line.append(String.format(java.util.Locale.US, "%.4f,%.4f,%d,%.4f", capture, readback, if (full) 1 else 0, offset))
        for (i in 0 until 12) line.append(',').append(String.format(java.util.Locale.US, "%.5f", head[i]))
        for (i in 0 until 12) line.append(',').append(String.format(java.util.Locale.US, "%.5f", measured[i]))
        for (i in 0 until 3) line.append(',').append(String.format(java.util.Locale.US, "%.4f", camera.getOrElse(i) { Double.NaN }))
        for (i in 0 until 4) line.append(',').append(String.format(java.util.Locale.US, "%.1f", roi.getOrElse(i) { Float.NaN }))
        for (i in 0 until 12) line.append(',').append(String.format(java.util.Locale.US, "%.5f", presented[i]))
        line.append(String.format(java.util.Locale.US, ",%.4f,%.4f,%.4f", viewerRate, depthScale, stereoDepth))
        runCatching { w.write(line.toString()); w.newLine(); if (++lines % 30 == 0) w.flush() }
    }

    @Synchronized fun close() {
        runCatching { writer?.close() }
        writer = null
    }

    companion object {
        const val MAX_LINES = 60_000
        const val KEEP_BYTES = 150_000L
    }
}
