package com.robotvision.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.view.View
import com.robotvision.vision.CalibrationState
import com.robotvision.vision.VisionResult

class OverlayView(context: Context) : View(context) {
    private var result: VisionResult? = null

    private val personPaint = Paint().apply {
        color = Color.CYAN
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }
    private val arucoPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }
    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 40f
        isAntiAlias = true
    }

    fun updateResult(newResult: VisionResult) {
        result = newResult
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val res = result ?: return
        val w = width.toFloat()
        val h = height.toFloat()

        for (p in res.persons) {
            val left = (p.uNorm - p.widthNorm / 2f) * w
            val top = (p.vNorm - p.heightNorm / 2f) * h
            val right = (p.uNorm + p.widthNorm / 2f) * w
            val bottom = (p.vNorm + p.heightNorm / 2f) * h
            canvas.drawRect(left, top, right, bottom, personPaint)
            val distText = if (p.zMeters > 0f) String.format("%.2f m", p.zMeters) else "-- m"
            canvas.drawText(distText, left, top - 10f, textPaint)
        }

        for (a in res.arucos) {
            val path = Path().apply {
                moveTo(a.cornersNorm[0] * w, a.cornersNorm[1] * h)
                lineTo(a.cornersNorm[2] * w, a.cornersNorm[3] * h)
                lineTo(a.cornersNorm[4] * w, a.cornersNorm[5] * h)
                lineTo(a.cornersNorm[6] * w, a.cornersNorm[7] * h)
                close()
            }
            canvas.drawPath(path, arucoPaint)
            canvas.drawText("ArUco #${a.id}: ${String.format("%.2f m", a.zRealMeters)}", a.cornersNorm[0] * w, a.cornersNorm[1] * h - 10f, textPaint)
        }

        textPaint.color = when (res.state) {
            CalibrationState.CALIBRATED -> Color.GREEN
            CalibrationState.DEGRADED -> Color.YELLOW
            CalibrationState.NEEDS_RECALIBRATION -> Color.RED
        }
        canvas.drawText(res.state.label, 32f, 64f, textPaint)
        textPaint.color = Color.WHITE
    }
}
