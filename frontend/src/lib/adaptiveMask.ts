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

export function estimateTextWidthPx(text: string, fontPx: number): number {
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
  return total
}

function wrapParagraphBalanced(paragraph: string, fontPx: number, maxTextW: number): string[] {
  const clean = (paragraph || '').replace(/\s+/g, ' ').trim()
  if (!clean) return []
  if (estimateTextWidthPx(clean, fontPx) <= maxTextW) return [clean]

  const words = clean.split(' ')
  if (words.length <= 1) {
    const out: string[] = []
    let buf = ''
    for (const ch of clean) {
      const cand = buf + ch
      if (buf && estimateTextWidthPx(cand, fontPx) > maxTextW) {
        out.push(buf)
        buf = ch
      } else {
        buf = cand
      }
    }
    if (buf) out.push(buf)
    return out
  }

  const totalW = estimateTextWidthPx(clean, fontPx)
  if (totalW <= maxTextW * 1.85) {
    let best: string[] | null = null
    let bestScore = Number.POSITIVE_INFINITY
    for (let i = 1; i < words.length; i++) {
      const l1 = words.slice(0, i).join(' ')
      const l2 = words.slice(i).join(' ')
      const w1 = estimateTextWidthPx(l1, fontPx)
      const w2 = estimateTextWidthPx(l2, fontPx)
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
    if (cur.length > 0 && estimateTextWidthPx(cand, fontPx) > limit) {
      if (estimateTextWidthPx(cand, fontPx) <= maxTextW && words.length - cur.length < 2) {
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
    if (estimateTextWidthPx(ln, fontPx) <= maxTextW || !ln.includes(' ')) {
      checked.push(ln)
      continue
    }
    let sub: string[] = []
    for (const w of ln.split(' ')) {
      const cand = sub.length > 0 ? `${sub.join(' ')} ${w}` : w
      if (sub.length > 0 && estimateTextWidthPx(cand, fontPx) > maxTextW) {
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

function wrapBlock(text: string, fontPx: number, maxTextW: number): string[] {
  const rawLines = (text || '')
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .map((s) => s.trim())
    .filter(Boolean)
  const out: string[] = []
  for (const rl of rawLines) {
    if (estimateTextWidthPx(rl, fontPx) <= maxTextW) out.push(rl)
    else out.push(...wrapParagraphBalanced(rl, fontPx, maxTextW))
  }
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

  const naturalPrimaryLines = primaryText ? primaryText.split(/\r?\n/).filter((ln) => ln.trim().length > 0).length : 0
  const naturalSecondaryLines = secondaryText
    ? secondaryText.split(/\r?\n/).filter((ln) => ln.trim().length > 0).length
    : 0
  const naturalTotalLines = Math.max(1, naturalPrimaryLines + naturalSecondaryLines)

  const balancedWrapW = Math.min(maxInnerW, canvasW * (maxWidthPct / 100))

  let curFont = baseFontPx
  let pLines: string[] = []
  let sLines: string[] = []
  while (true) {
    const secFont = Math.max(8, curFont * 0.82)
    pLines = wrapBlock(primaryText, curFont, style.maskEnabled ? Math.min(maxInnerW, balancedWrapW * 1.06) : balancedWrapW)
    sLines = secondaryText ? wrapBlock(secondaryText, secFont, style.maskEnabled ? Math.min(maxInnerW, balancedWrapW * 1.06) : balancedWrapW) : []
    const totalLines = pLines.length + sLines.length
    const totalTextH =
      pLines.length * (curFont * style.lineSpacing) + sLines.length * (secFont * style.lineSpacing)
    const lineCap = Math.max(naturalTotalLines, primaryText && secondaryText ? 4 : 2)
    if (!style.maskEnabled || !style.maskAutoLayout) break
    if ((totalLines <= lineCap && totalTextH <= maxInnerH) || curFont <= minFontPx + 0.25) break
    curFont = Math.max(minFontPx, curFont - Math.max(0.8, baseFontPx * 0.06))
  }

  const secFont = Math.max(8, curFont * 0.82)
  const measuredW = Math.max(
    0,
    ...pLines.map((l) => estimateTextWidthPx(l, curFont)),
    ...sLines.map((l) => estimateTextWidthPx(l, secFont))
  )
  const measuredH =
    pLines.length * (curFont * style.lineSpacing) + sLines.length * (secFont * style.lineSpacing)

  let ocrX1: number | null = null
  let ocrY1: number | null = null
  let ocrX2: number | null = null
  let ocrY2: number | null = null
  let ocrW = 0
  let ocrH = 0
  if (style.maskEnabled && ocrBbox) {
    const ox = Math.max(0, Math.min(1, ocrBbox.x))
    const oy = Math.max(0, Math.min(1, ocrBbox.y))
    const ow = Math.max(0.02, Math.min(1, ocrBbox.w))
    const oh = Math.max(0.02, Math.min(1, ocrBbox.h))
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
      ? clampedMaxBoxW
      : Math.min(clampedMaxBoxW, Math.max(measuredW + padX * 2 + textSlack, ocrW + padX))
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
    padX: Math.round(padX),
    padY: Math.round(padY),
    radiusPx,
    horizontalAlign: style.horizontalAlign,
  }
}
