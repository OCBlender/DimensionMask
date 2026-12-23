// Copyright 2026 PICO. All rights reserved.
package com.pico.spatial.ml.sample.facelandmarker

/**
 * Camera and asset contract for the shipped face models, not defaults for other perception
 * features.
 */
object FaceModelContract {
    const val WIDTH = 3248
    const val HEIGHT = 2464
    const val ASSETS = "SpatialML/face-landmarker"
    const val PREPROCESSING_BACKEND = 0
    /** CPU crop used up to 0.3.15: copies the 24 MB camera image once per crop (RESHAPE) before sampling it. */
    const val CROP_COMPATIBLE = "face_landmark_cpu"
    /**
     * 0.3.16: the same crop, bit-identical output, reading the camera image as the flat pixel list it
     * already is (no copy), about 2 ms less per crop on the headset. Its image input is declared as
     * [H*W, 3] instead of [1, H, W, 3]; if a system update ever refuses that, the runner falls back to
     * [CROP_COMPATIBLE].
     */
    const val CROP_DIRECT = "face_landmark_cpu_direct"
}
