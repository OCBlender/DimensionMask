package com.pico.spatial.ml.sample.facelandmarker

/**
 * Asks for a camera frame just after a new one has become available (0.3.16).
 *
 * The passthrough camera hands SpatialML a new image every 1/30 s, about 17-21 ms after its exposure.
 * Up to 0.3.15 the tracking loop asked again as soon as the previous frame was done, with no relation
 * to that rhythm: a request shortly before a new image got the old one once more (a whole pass spent
 * on nothing), and the new image then waited for that pass. Measured on the headset, an image was
 * 18-52 ms old when tracking started on it, 27-35 ms on average, and differently for every frame.
 *
 * In step with the camera the wait is the availability delay plus a small margin, the same for every
 * frame. That delay is not documented and jitters by a few ms, so [offset] is found while running:
 * every request that was on time and got a new image moves it a little earlier, every one that was
 * too early (old image again) moves it later by much more, which settles where about one request in
 * a hundred is too early.
 *
 * It never does worse than 0.3.15: whenever the previous pass ended too late to wait, the request
 * goes out immediately as before, and if more than about one request in eight comes back with an old
 * image (the camera is not on its usual rhythm) pacing switches itself off, for 5 s at first and for
 * longer each time it happens again.
 *
 * Times are seconds on the clock of the capture timestamps (System.nanoTime).
 */
class FramePacer(private val period: Double = 1.0 / 30) {
    @Volatile var enabled = true

    /** Seconds after the expected exposure at which the next request goes out. */
    var offset = START
        private set
    var onTime = 0
        private set
    var tooEarly = 0
        private set
    var unpaced = 0
        private set
    var pauses = 0
        private set

    private var lastCapture = Double.NaN
    private var planned = Double.NaN
    private var earlyShare = 0.0
    private var pausedUntil = Double.NEGATIVE_INFINITY
    private var pause = PAUSE
    private var sincePause = 0
    /** Until the first request that was too early, move faster: the delay is found within a few seconds. */
    private var searching = true

    /** Forget the rhythm (tracking restarted or paused). */
    fun reset() {
        lastCapture = Double.NaN
        planned = Double.NaN
    }

    /** Seconds to wait before the next camera request; 0 = ask now (the 0.3.15 behaviour). */
    fun waitBefore(now: Double): Double {
        planned = Double.NaN
        if (!enabled || lastCapture.isNaN() || now < pausedUntil) return 0.0
        val target = lastCapture + period + offset
        val wait = target - now
        // Late already (the pass overran), or the last image is implausibly new: do not wait.
        if (wait <= 0.0 || wait > period) return 0.0
        planned = target
        return wait
    }

    /** Outcome of the request made at [submitted]: the exposure time it returned and whether that was a new image. */
    fun report(submitted: Double, capture: Double, fresh: Boolean) {
        val paced = !planned.isNaN() && submitted - planned < LATE && submitted - planned > -LATE
        planned = Double.NaN
        if (fresh && (lastCapture.isNaN() || capture > lastCapture)) lastCapture = capture
        if (!paced) {
            unpaced++
            return
        }
        if (fresh) {
            onTime++
            offset -= if (searching) EARLIER_FIRST else EARLIER
        } else {
            tooEarly++
            searching = false
            offset += LATER
        }
        offset = offset.coerceIn(MIN, MAX)
        earlyShare += SHARE_RATE * ((if (fresh) 0.0 else 1.0) - earlyShare)
        if (++sincePause >= CALM) pause = PAUSE
        if (earlyShare > SHARE_LIMIT) {
            pausedUntil = submitted + pause
            // A first disturbance is usually a passing one (seen when the unworn headset changes power
            // state): look for the delay quickly again afterwards. Repeated ones: stay careful.
            searching = pause <= PAUSE
            pause = minOf(pause * 2, PAUSE_MAX)
            sincePause = 0
            earlyShare = 0.0
            offset = maxOf(offset, START)
            pauses++
        }
    }

    companion object {
        const val START = .022
        const val MIN = .012
        const val MAX = .026
        /** Per request that was on time and got a new image. */
        const val EARLIER = .00001
        const val EARLIER_FIRST = .00005
        /** Per request that was too early: 80 times more, so about 1 in 80 ends up too early. */
        const val LATER = .0008
        /** A request counts as paced only if it went out within this of its planned time. */
        const val LATE = .003
        /** Share of paced requests that were too early, over about the last 35. */
        const val SHARE_RATE = .03
        const val SHARE_LIMIT = .12
        const val PAUSE = 5.0
        const val PAUSE_MAX = 60.0
        /** Paced requests without a pause after which the next pause is short again. */
        const val CALM = 600
    }
}
