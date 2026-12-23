// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.facelandmarker

import com.pico.spatial.ml.sample.perception.StageRegistration

/** One completed exposure. The runner registers spatial data into Stage before publishing it. */
data class FaceFrame(
    val sequence: Int,
    val hasFace: Boolean,
    val captureSeconds: Double,
    val readbackSeconds: Double,
    val freshCameraFrame: Boolean,
    val trackingIdentity: Float,
    val needsDetection: Boolean,
    val captureCameraPose: FloatArray,
    val pose: FloatArray,
    val vertices: FloatArray,
    val outputs: FaceOutputs,
    val blendshapes: FloatArray = FloatArray(0),
    /** Landmark ROI in working-image pixels: centre x, centre y, side, rotation (0.3.9). */
    val roi: FloatArray = FloatArray(0),
    /** Working-image intrinsics fx, fy, principal x, principal y (0.3.9). */
    val intrinsics: FloatArray = FloatArray(0),
    /** Weight the stabiliser gave this measurement: 1 = wearer's head at rest (0.3.14). */
    val trust: Float = 1f,
) {
    fun inStage(serviceToStage: FloatArray): FaceFrame =
        if (!hasFace) this
        else
            copy(
                pose = StageRegistration.multiply(serviceToStage, pose),
                vertices =
                    if (outputs.mesh) StageRegistration.transformVertices(serviceToStage, vertices)
                    else FloatArray(0),
            )

    /** Rigid shift of the whole registered face (depth-scale correction, 0.3.10). */
    fun translated(dx: Float, dy: Float, dz: Float): FaceFrame {
        if (!hasFace) return this
        val p = pose.copyOf()
        p[3] += dx; p[7] += dy; p[11] += dz
        val v = vertices.copyOf()
        for (i in v.indices step 3) { v[i] += dx; v[i + 1] += dy; v[i + 2] += dz }
        return copy(pose = p, vertices = v)
    }

    /**
     * Uniform scale of the whole registered face about [origin] (the camera the face was seen from):
     * every point stays on its viewing ray, so the face keeps its place and size in the image and
     * only its distance changes (0.3.15).
     */
    fun scaledAbout(origin: FloatArray, scale: Float): FaceFrame {
        if (!hasFace || scale == 1f) return this
        val p = pose.copyOf()
        for (row in 0..2) {
            for (column in 0..2) p[row * 4 + column] *= scale
            p[row * 4 + 3] = origin[row] + scale * (p[row * 4 + 3] - origin[row])
        }
        val v = vertices.copyOf()
        for (i in v.indices) v[i] = origin[i % 3] + scale * (v[i] - origin[i % 3])
        return copy(pose = p, vertices = v)
    }

    fun withPresentationGeometry(filtered: FacePoseMeshStabilizer.Result): FaceFrame =
        copy(
            pose = filtered.pose,
            vertices = if (outputs.mesh) filtered.vertices else FloatArray(0),
        )
}
