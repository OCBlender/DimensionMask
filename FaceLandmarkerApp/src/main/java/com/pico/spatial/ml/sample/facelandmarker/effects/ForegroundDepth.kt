package com.pico.spatial.ml.sample.facelandmarker

import android.os.SharedMemory
import com.pico.spatial.ml.readback.readbackContentSuspend
import com.pico.spatial.ml.securemr.GlobalTensor
import com.pico.spatial.ml.securemr.SpatialMLInstance
import com.pico.spatial.ml.securemr.SpatialMLSession
import com.pico.spatial.ml.securemr.Tensor
import java.nio.ByteOrder
import kotlinx.coroutines.delay
import kotlinx.coroutines.withTimeout

/** Optional, single-flight sensor. Never reads VST colour frames. Runs off the UI thread. */
internal class ForegroundDepth(private val instance: SpatialMLInstance) {
    private val session = checkNotNull(instance.createSession(
        SpatialMLSession.InitInfo(160, 128, 0, 0, 0, SpatialMLSession.ContainerType.DISABLED)
    ))
    private fun matrix(h: Int, w: Int) = session.newGlobalTensor(
        Tensor.MultiDimensionalInitInfo(Tensor.DataType.FLOAT32, intArrayOf(h, w), 1))
    private val map = matrix(128, 160)
    private val ticket = matrix(1, 1)
    private val published = matrix(1, 1)
    private val sample = session.newPipeline().apply { getDepthMap(map) }
    private val fence = session.newPipeline().apply { copy(ticket, published) }
    private var sequence = 0
    private fun write(t: GlobalTensor, v: Float) {
        SharedMemory.create("DepthSeq", 4).use { mem ->
            val bytes = mem.mapReadWrite()
            try { bytes.order(ByteOrder.nativeOrder()).putFloat(v) } finally { SharedMemory.unmap(bytes) }
            t.tensorResource = mem
        }
    }
    private suspend fun floats(t: GlobalTensor, n: Int): FloatArray =
        t.readbackContentSuspend().use { content ->
            val b = content.buffer.duplicate().order(ByteOrder.nativeOrder())
            b.rewind(); require(b.remaining() == 4*n)
            FloatArray(n).also { b.asFloatBuffer().get(it) }
        }
    suspend fun next(): FloatArray = withTimeout(650L) {
        check(instance.ready)
        if (sequence == 0) write(published, 0f)
        val seq = (++sequence).toFloat()
        write(ticket, seq)
        val task = sample.submit(emptyMap(), null, null)
        fence.submit(emptyMap(), null, task)
        while (floats(published, 1)[0] != seq) delay(4)
        floats(map, 160*128)
    }
}
