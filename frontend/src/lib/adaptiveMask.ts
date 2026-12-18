import { SubtitleStyleConfig } from './subtitleStyle'

export interface OcrBBox {
  x: number
  y: number
  w: number
  h: number
}

export interface AdaptiveMaskLayout {
  primaryLines: string[]
  secondaryLines: string[]
  fontPx: number
  secondaryFontPx: number
  boxX: number
  boxY: number
  boxW: number
  boxH: number
  maxBoxWidthPx: number
  padX: number
  padY: number
  radiusPx: number
  horizontalAlign: 'left' | 'center' | 'right'
}

function isCjkChar(ch: string): boolean {
  const code = ch.charCodeAt(0)
  return (
    (code >= 0x4e00 && code <= 0x9fff) ||
    (code >= 0x3400 && code <= 0x4dbf) ||
    (code >= 0x3040 && code <= 0x30ff) ||
    (code >= 0xac00 && code <= 0xd7af) ||
    (code >= 0xff00 && code <= 0xffef)
  )
}

export function estimateTextWidthPx(text: string, fontPx: number, boldFactor = 1.0): number {
  if (!text) return 0
  let total = 0
  for (const ch of text) {
    if (isCjkChar(ch)) total += fontPx * 1.04
    else if ("iIl1jtrf.,;:'!|[]()".includes(ch)) total += fontPx * 0.3
    else if (ch === ' ') total += fontPx * 0.28
    else if ('mwMW@#%&'.includes(ch)) total += fontPx * 0.82
    else if (ch !== ch.toLowerCase() && ch === ch.toUpperCase()) total += fontPx * 0.65
    else total += fontPx * 0.54
  }
  return total * boldFactor
}

function wrapParagraphBalanced(paragraph: string, fontPx: number, maxTextW: number, boldFactor = 1.0): string[] {
  const clean = (paragraph || '').replace(/\s+/g, ' ').trim()
  if (!clean) return []
  if (estimateTextWidthPx(clean, fontPx, boldFactor) <= maxTextW) return [clean]

  const words = clean.split(' ')
  if (words.length <= 1) {
    const out: string[] = []
    let buf = ''
    for (const ch of clean) {
      const cand = buf + ch
      if (buf && estimateTextWidthPx(cand, fontPx, boldFactor) > maxTextW) {
        out.push(buf)
        buf = ch
      } else {
        buf = cand
      }
    }
    if (buf) out.push(buf)
    return out
  }

  const totalW = estimateTextWidthPx(clean, fontPx, boldFactor)
  if (totalW <= maxTextW * 1.85) {
    let best: string[] | null = null
    let bestScore = Number.POSITIVE_INFINITY
    for (let i = 1; i < words.length; i++) {
      const l1 = words.slice(0, i).join(' ')
      const l2 = words.slice(i).join(' ')
      const w1 = estimateTextWidthPx(l1, fontPx, boldFactor)
      const w2 = estimateTextWidthPx(l2, fontPx, boldFactor)
      if (w1 <= maxTextW && w2 <= maxTextW) {
        const score = Math.abs(w1 - w2) + (w1 > w2 * 1.12 ? maxTextW * 0.04 : 0)
        if (score < bestScore) {
          bestScore = score
          best = [l1, l2]
        }
      }
    }
    if (best) return best
  }

  const estLines = maxTextW > 0 ? Math.max(2, Math.ceil(totalW / maxTextW)) : 2
  const targetW =
    estLines > 2 ? maxTextW : Math.min(maxTextW, Math.max(totalW / 1.95, maxTextW * 0.6))

  const lines: string[] = []
  let cur: string[] = []
  for (let i = 0; i < words.length; i++) {
    const word = words[i]
    const cand = cur.length > 0 ? `${cur.join(' ')} ${word}` : word
    const limit = lines.length + 1 >= estLines ? maxTextW : targetW
    if (cur.length > 0 && estimateTextWidthPx(cand, fontPx, boldFactor) > limit) {
      if (estimateTextWidthPx(cand, fontPx, boldFactor) <= maxTextW && words.length - cur.length < 2) {
        cur.push(word)
        continue
      }
      lines.push(cur.join(' '))
      cur = [word]
    } else {
      cur.push(word)
    }
  }
  if (cur.length > 0) lines.push(cur.join(' '))

  const checked: string[] = []
  for (const ln of lines) {
    if (estimateTextWidthPx(ln, fontPx, boldFactor) <= maxTextW || !ln.includes(' ')) {
      checked.push(ln)
      continue
    }
    let sub: string[] = []
    for (const w of ln.split(' ')) {
      const cand = sub.length > 0 ? `${sub.join(' ')} ${w}` : w
      if (sub.length > 0 && estimateTextWidthPx(cand, fontPx, boldFactor) > maxTextW) {
        checked.push(sub.join(' '))
        sub = [w]
      } else {
        sub.push(w)
      }
    }
    if (sub.length > 0) checked.push(sub.join(' '))
  }
  return checked
}

function wrapBlock(text: string, fontPx: number, maxTextW: number, boldFactor = 1.0): string[] {
  const rawLines = (text || '')
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .map((s) => s.trim())
    .filter(Boolean)
  const out: string[] = []
  for (const rl of rawLines) {
    if (estimateTextWidthPx(rl, fontPx, boldFactor) <= maxTextW) out.push(rl)
    else out.push(...wrapParagraphBalanced(rl, fontPx, maxTextW, boldFactor))
  }
  return out
}

export function sanitizeOcrBboxForCue(
  bbox: OcrBBox | null | undefined,
  cueText = '',
  fallbackBbox: OcrBBox | null = null
): OcrBBox | null {
  if (!bbox || typeof bbox.w !== 'number' || typeof bbox.h !== 'number') return fallbackBbox
  if (bbox.w < 0.02 || bbox.h < 0.01) return fallbackBbox
  const lineCnt = Math.max(1, cueText.split(/\r?\n/).filter((ln) => ln.trim().length > 0).length)
  const maxPlausibleH =
    lineCnt === 1 ? 0.28 : lineCnt === 2 ? 0.36 : lineCnt === 3 ? 0.45 : Math.min(0.92, lineCnt * 0.15)
  if (bbox.h > maxPlausibleH) {
    return fallbackBbox
  }
  return bbox
}

function medianNum(vals: number[]): number {
  const sorted = [...vals].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

/**
 * Infer a tight subtitle fallback bbox from nearby clean cues on the same region
 * when a segment is missing bbox or had a corrupt oversized OCR union box rejected.
 */
export function buildNeighborOcrFallbackMap<
  T extends {
    id: string
    region_id?: string | null
    original_text?: string | null
    translated_text?: string | null
    bbox?: OcrBBox | null
  },
>(segments: T[]): Map<string, OcrBBox> {
  const out = new Map<string, OcrBBox>()
  if (!segments || segments.length === 0) return out

  type CleanRef = {
    idx: number
    regionId: string
    bbox: OcrBBox
    maxLineLen: number
    lineCnt: number
  }
  const allClean: CleanRef[] = []
  const byRegion = new Map<string, CleanRef[]>()

  segments.forEach((seg, idx) => {
    const orig = (seg.original_text || '').trim()
    const trans = (seg.translated_text || '').trim()
    const clean = sanitizeOcrBboxForCue(seg.bbox, orig || trans, null)
    if (!clean || clean.h > 0.18 || clean.w * clean.h > 0.14) return
    const lines = (orig || trans)
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean)
    const maxLineLen = lines.reduce((m, ln) => Math.max(m, ln.length), 0)
    const reg = seg.region_id || 'bottom'
    const ref: CleanRef = {
      idx,
      regionId: reg,
      bbox: clean,
      maxLineLen,
      lineCnt: Math.max(1, lines.length),
    }
    allClean.push(ref)
    const list = byRegion.get(reg)
    if (list) list.push(ref)
    else byRegion.set(reg, [ref])
  })

  if (allClean.length === 0) return out

  segments.forEach((seg, idx) => {
    const orig = (seg.original_text || '').trim()
    const trans = (seg.translated_text || '').trim()
    if (sanitizeOcrBboxForCue(seg.bbox, orig || trans, null)) return

    const reg = seg.region_id || 'bottom'
    const pool = byRegion.get(reg) || allClean
    const nearest = [...pool]
      .sort((a, b) => Math.abs(a.idx - idx) - Math.abs(b.idx - idx))
      .slice(0, 8)
    if (nearest.length === 0) return

    const yMed = medianNum(nearest.map((n) => n.bbox.y))
    const hMed = medianNum(nearest.map((n) => n.bbox.h))
    const cxMed = medianNum(nearest.map((n) => n.bbox.x + n.bbox.w / 2))
    const widths = nearest.map((n) => n.bbox.w)
    const charRatios = nearest
      .filter((n) => n.maxLineLen >= 2)
      .map((n) => n.bbox.w / n.maxLineLen)

    const curLines = (orig || trans)
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean)
    const maxLineCur = curLines.reduce((m, ln) => Math.max(m, ln.length), 0)
    let wEst =
      charRatios.length > 0 && maxLineCur >= 2
        ? Math.max(Math.min(...widths) * 0.9, medianNum(charRatios) * maxLineCur)
        : medianNum(widths)
    wEst = Math.max(0.16, Math.min(0.86, wEst))

    const nbLineMed = medianNum(nearest.map((n) => n.lineCnt))
    let hEst = hMed
    if (curLines.length > nbLineMed) {
      const maxFallbackH = curLines.length >= 4 ? 0.85 : 0.32
      hEst = Math.min(maxFallbackH, hMed * (curLines.length / Math.max(1, nbLineMed)))
    }
    const xEst = Math.max(0.02, Math.min(0.98 - wEst, cxMed - wEst / 2))
    const yEst = Math.max(0.02, Math.min(0.98 - hEst, yMed))
    out.set(seg.id, {
      x: Number(xEst.toFixed(4)),
      y: Number(yEst.toFixed(4)),
      w: Number(wEst.toFixed(4)),
      h: Number(hEst.toFixed(4)),
    })
  })

  return out
}

export function computeAdaptiveMaskLayout(params: {
  primaryText: string
  secondaryText?: string
  style: SubtitleStyleConfig
  canvasW: number
  canvasH: number
  ocrBbox?: OcrBBox | null
  bottomControlsPx?: number
}): AdaptiveMaskLayout {
  const {
    primaryText,
    secondaryText = '',
    style,
    canvasW,
    canvasH,
    ocrBbox,
    bottomControlsPx = 0,
  } = params

  const scaleY = Math.max(0.15, canvasH / 480)
  const baseFontPx = Math.max(8, style.fontSize * scaleY * 0.72)
  const minFontPx = Math.max(8, Math.min(baseFontPx, (style.maskMinFontSize || 22) * scaleY * 0.72))
  const padX = Math.max(2, style.bgPaddingX * scaleY)
  const padY = Math.max(2, style.bgPaddingY * scaleY)
  const radiusPx = Math.max(0, Math.round(style.bgRadius * scaleY * 0.75))

  const safeMarginX = Math.max(4, style.marginH * scaleY)
  const safeMarginTop = Math.max(2, style.marginV * scaleY)
  const safeMarginBottom = Math.max(2, style.marginV * scaleY, bottomControlsPx)

  const maxWidthPct = Math.max(
    40,
    Math.min(100, (style.maskEnabled ? style.maskMaxWidthPct : style.maxWidthPercent) || style.maxWidthPercent || 94)
  )
  const maxHeightPct = Math.max(12, Math.min(75, style.maskMaxHeightPct || 38))

  const maxBoxW =
    !style.maskAutoSize && style.maskFixedWidthPct != null
      ? Math.min(canvasW - safeMarginX * 2, canvasW * (Math.max(20, Math.min(100, style.maskFixedWidthPct)) / 100))
      : Math.min(canvasW - safeMarginX * 2, canvasW * (maxWidthPct / 100))
  const clampedMaxBoxW = Math.max(100, maxBoxW)

  const maxBoxH = !style.maskEnabled
    ? Math.max(40, canvasH - safeMarginTop - safeMarginBottom)
    : !style.maskAutoSize && style.maskFixedHeightPx != null
      ? Math.min(canvasH - safeMarginTop - safeMarginBottom, Math.max(24, style.maskFixedHeightPx * scaleY))
      : Math.min(canvasH - safeMarginTop - safeMarginBottom, canvasH * (maxHeightPct / 100))
  const clampedMaxBoxH = Math.max(36, maxBoxH)

  const maxInnerW = Math.max(48, clampedMaxBoxW - padX * 2)
  const maxInnerH = Math.max(20, clampedMaxBoxH - padY * 2)

  const rawP = (primaryText || '')
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .map((ln) => ln.trim())
    .filter(Boolean)
  const rawS = (secondaryText || '')
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .map((ln) => ln.trim())
    .filter(Boolean)
  const naturalPrimaryLines = rawP.length
  const naturalSecondaryLines = rawS.length
  const naturalTotalLines = Math.max(1, naturalPrimaryLines + naturalSecondaryLines)
  const totalChars = rawP.reduce((acc, s) => acc + s.length, 0) + rawS.reduce((acc, s) => acc + s.length, 0)

  const boldFactor = style.bold ? 1.07 : 1.0
  const hasBoxPad = style.maskEnabled || style.backgroundEnabled
  const textOuterPad = hasBoxPad ? padX * 2 : 8
  const absMaxBoxW = Math.max(100, Math.min(canvasW - 8, canvasW * 0.96))
  const absMaxInnerW = Math.max(48, absMaxBoxW - textOuterPad)

  const balancedWrapW = Math.min(maxInnerW, canvasW * (maxWidthPct / 100))
  const initWrapW = style.maskEnabled ? Math.min(maxInnerW, balancedWrapW * 1.06) : balancedWrapW

  const firstP = wrapBlock(primaryText, baseFontPx, initWrapW, boldFactor)
  const firstS = secondaryText ? wrapBlock(secondaryText, Math.max(8, baseFontPx * 0.82), initWrapW, boldFactor) : []
  const firstTotalLines = firstP.length + firstS.length
  const tierHeightFrac =
    naturalTotalLines <= 2
      ? 0.26
      : naturalTotalLines === 3
        ? 0.32
        : naturalTotalLines === 4
          ? 0.35
          : naturalTotalLines <= 6
            ? 0.38
            : 0.42
  const effectiveMaxH = style.maskEnabled ? maxInnerH : Math.min(maxInnerH, canvasH * tierHeightFrac)
  const firstH =
    firstP.length * (baseFontPx * style.lineSpacing) +
    firstS.length * (Math.max(8, baseFontPx * 0.82) * style.lineSpacing)

  let expandedHorizontally = false
  let effWrapW = initWrapW
  if (!(style.maskEnabled && !style.maskAutoSize) && (firstTotalLines > naturalTotalLines || naturalTotalLines >= 3 || firstH > effectiveMaxH)) {
    effWrapW = Math.max(initWrapW, absMaxInnerW)
    expandedHorizontally = effWrapW > initWrapW + 4
  }

  // Genuine long prose lines (> full screen width even at 0.76x font) wrap gracefully to 2 balanced lines
  // so 3-line subtitles aren't shrunk down to the same tiny font as 5-10 line blocks.
  const longThreshPrimary = effWrapW / 0.76
  const longThreshSecondary = effWrapW / (0.76 * 0.82)
  const longLinesCount =
    rawP.filter((ln) => estimateTextWidthPx(ln, baseFontPx, boldFactor) > longThreshPrimary).length +
    rawS.filter((ln) => estimateTextWidthPx(ln, baseFontPx * 0.82, boldFactor) > longThreshSecondary).length

  const tierMinScale =
    naturalTotalLines <= 1
      ? totalChars > 130
        ? 0.58
        : 0.76
      : naturalTotalLines === 2
        ? totalChars > 160
          ? 0.56
          : 0.72
        : naturalTotalLines === 3
          ? totalChars > 220
            ? 0.56
            : 0.68
          : naturalTotalLines === 4
            ? 0.52
            : naturalTotalLines <= 6
              ? 0.44
              : 0.36
  const minAutoFontPx = style.maskEnabled
    ? minFontPx
    : Math.max(8.5 * scaleY, Math.min(baseFontPx, baseFontPx * tierMinScale))
  const baseLineCap =
    naturalTotalLines >= 3
      ? naturalTotalLines
      : secondaryText && naturalPrimaryLines <= 1 && naturalSecondaryLines <= 1
        ? 3
        : Math.max(naturalTotalLines, 2)
  const lineCap = style.maskEnabled ? baseLineCap : baseLineCap + longLinesCount
  const allowAutoShrink = style.maskEnabled ? style.maskAutoLayout : !style.manualFontSize

  let curFont = baseFontPx
  let pLines: string[] = []
  let sLines: string[] = []
  while (true) {
    const secFont = Math.max(8, curFont * 0.82)
    pLines = wrapBlock(primaryText, curFont, effWrapW, boldFactor)
    sLines = secondaryText ? wrapBlock(secondaryText, secFont, effWrapW, boldFactor) : []
    const totalLines = pLines.length + sLines.length
    const totalTextH =
      pLines.length * (curFont * style.lineSpacing) + sLines.length * (secFont * style.lineSpacing)
    if (!allowAutoShrink) break
    if ((totalLines <= lineCap && totalTextH <= effectiveMaxH) || curFont <= minAutoFontPx + 0.25) break
    curFont = Math.max(minAutoFontPx, curFont - Math.max(0.8, baseFontPx * 0.06))
  }

  const secFont = Math.max(8, curFont * 0.82)
  const measuredW = Math.max(
    0,
    ...pLines.map((l) => estimateTextWidthPx(l, curFont, boldFactor)),
    ...sLines.map((l) => estimateTextWidthPx(l, secFont, boldFactor))
  )
  const measuredH =
    pLines.length * (curFont * style.lineSpacing) + sLines.length * (secFont * style.lineSpacing)
  const effectiveMaxBoxW = expandedHorizontally ? Math.max(clampedMaxBoxW, absMaxBoxW) : clampedMaxBoxW

  let ocrX1: number | null = null
  let ocrY1: number | null = null
  let ocrX2: number | null = null
  let ocrY2: number | null = null
  let ocrW = 0
  let ocrH = 0
  const cleanOcrBbox = sanitizeOcrBboxForCue(ocrBbox, primaryText || secondaryText)
  if (style.maskEnabled && cleanOcrBbox) {
    const ox = Math.max(0, Math.min(1, cleanOcrBbox.x))
    const oy = Math.max(0, Math.min(1, cleanOcrBbox.y))
    const ow = Math.max(0.02, Math.min(1, cleanOcrBbox.w))
    const oh = Math.max(0.02, Math.min(1, cleanOcrBbox.h))
    ocrX1 = ox * canvasW
    ocrY1 = oy * canvasH
    ocrX2 = Math.min(canvasW, (ox + ow) * canvasW)
    ocrY2 = Math.min(canvasH, (oy + oh) * canvasH)
    ocrW = Math.max(0, ocrX2 - ocrX1)
    ocrH = Math.max(0, ocrY2 - ocrY1)
  }

  const textSlack = measuredW > 0 ? Math.max(8, curFont * 0.45) : 0
  let boxW =
    !style.maskAutoSize && style.maskFixedWidthPct != null
      ? effectiveMaxBoxW
      : Math.min(effectiveMaxBoxW, Math.max(measuredW + padX * 2 + textSlack, ocrW + padX))
  let boxH =
    !style.maskAutoSize && style.maskFixedHeightPx != null
      ? Math.max(clampedMaxBoxH, measuredH + padY * 2)
      : Math.max(measuredH + padY * 2, ocrH + padY)

  boxW = Math.min(canvasW - 8, Math.max(40, boxW))
  boxH = Math.min(canvasH - 8, Math.max(24, boxH))

  let cx = canvasW / 2
  let cy = canvasH - safeMarginBottom - boxH / 2
  const hasOcrBox = Boolean(style.maskEnabled && style.maskAutoLayout && ocrX1 != null && ocrY1 != null && ocrX2 != null && ocrY2 != null)
  const useManualPos = !hasOcrBox && style.posX != null && style.posY != null
  if (hasOcrBox && ocrX1 != null && ocrY1 != null && ocrX2 != null && ocrY2 != null) {
    const ocrCxNorm = ((ocrX1 + ocrX2) / 2) / Math.max(1, canvasW)
    const ocrCyNorm = ((ocrY1 + ocrY2) / 2) / Math.max(1, canvasH)
    const ocrWNorm = ocrW / Math.max(1, canvasW)
    const isOffCenterMidLabel =
      ocrCyNorm > 0.32 && ocrCyNorm < 0.68 && Math.abs(ocrCxNorm - 0.5) > 0.25 && ocrWNorm < 0.35

    if (style.horizontalAlign === 'left') {
      cx = isOffCenterMidLabel ? (ocrX1 + ocrX2) / 2 : safeMarginX + boxW / 2
    } else if (style.horizontalAlign === 'right') {
      cx = isOffCenterMidLabel ? (ocrX1 + ocrX2) / 2 : canvasW - safeMarginX - boxW / 2
    } else {
      cx = isOffCenterMidLabel ? (ocrX1 + ocrX2) / 2 : canvasW / 2
    }
    cy = (ocrY1 + ocrY2) / 2
  } else if (useManualPos && style.posX != null && style.posY != null) {
    cx = Math.max(0.05, Math.min(0.95, style.posX)) * canvasW
    const anchorY = Math.max(0.04, Math.min(0.98, style.posY)) * canvasH
    if (style.verticalPos === 'top') cy = anchorY + boxH / 2
    else if (style.verticalPos === 'middle') cy = anchorY
    else cy = anchorY - boxH / 2
  } else {
    if (style.horizontalAlign === 'left') cx = safeMarginX + boxW / 2
    else if (style.horizontalAlign === 'right') cx = canvasW - safeMarginX - boxW / 2
    else cx = canvasW / 2

    if (style.verticalPos === 'top') cy = safeMarginTop + boxH / 2
    else if (style.verticalPos === 'middle') cy = canvasH / 2
    else cy = canvasH - safeMarginBottom - boxH / 2
  }

  const padCoverY = Math.max(5, padY * 0.7, canvasH * 0.012)
  const effectiveBottomMargin =
    hasOcrBox && ocrY2 != null
      ? Math.max(Math.max(4, bottomControlsPx), Math.min(safeMarginBottom, canvasH - (ocrY2 + padCoverY)))
      : safeMarginBottom

  const minBx = !useManualPos ? safeMarginX : 4
  const maxBx = Math.max(minBx, (!useManualPos ? canvasW - safeMarginX : canvasW - 4) - boxW)
  const minBy = !useManualPos ? (hasOcrBox ? 4 : safeMarginTop) : 4
  const maxBy = Math.max(minBy, (!useManualPos ? canvasH - effectiveBottomMargin : canvasH - 4) - boxH)

  let boxX = Math.max(minBx, Math.min(maxBx, cx - boxW / 2))
  let boxY = Math.max(minBy, Math.min(maxBy, cy - boxH / 2))

  if (hasOcrBox && ocrX1 != null && ocrY1 != null && ocrX2 != null && ocrY2 != null) {
    const padCoverX = Math.max(10, padX * 0.9, canvasW * 0.025)
    const needX1 = Math.max(4, ocrX1 - padCoverX)
    const needX2 = Math.min(canvasW - 4, ocrX2 + padCoverX)
    if (needX1 < boxX) {
      boxX = needX1
      boxW = Math.min(canvasW - boxX - 4, Math.max(boxW, needX2 - boxX))
    }
    if (needX2 > boxX + boxW) {
      boxW = Math.min(canvasW - boxX - 4, needX2 - boxX)
    }

    const needY1 = Math.max(4, ocrY1 - padCoverY)
    const needY2 = Math.min(canvasH - 4, ocrY2 + padCoverY)
    if (needY2 > boxY + boxH) {
      boxH = Math.min(canvasH - boxY - 4, Math.max(boxH, needY2 - boxY))
    }
    if (needY1 < boxY) {
      const extraTop = boxY - needY1
      boxY = needY1
      boxH = Math.min(canvasH - boxY - 4, boxH + extraTop)
    }
    if (boxY + boxH > canvasH - 4) {
      boxY = Math.max(4, canvasH - 4 - boxH)
    }
  }

  return {
    primaryLines: pLines,
    secondaryLines: sLines,
    fontPx: Number(curFont.toFixed(1)),
    secondaryFontPx: Number(secFont.toFixed(1)),
    boxX: Math.round(boxX),
    boxY: Math.round(boxY),
    boxW: Math.round(boxW),
    boxH: Math.round(boxH),
    maxBoxWidthPx: Math.round(Math.min(canvasW - 8, Math.max(effectiveMaxBoxW, effWrapW + textOuterPad + Math.max(14, curFont * 0.75)))),
    padX: Math.round(padX),
    padY: Math.round(padY),
    radiusPx,
    horizontalAlign: style.horizontalAlign,
  }
}
