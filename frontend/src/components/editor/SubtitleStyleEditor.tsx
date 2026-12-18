import React, { useState } from 'react'
import { Bold, ChevronDown, ChevronLeft, ChevronUp, Italic, RotateCcw, Sparkles } from 'lucide-react'
import {
  BilingualOrder,
  DEFAULT_SUBTITLE_STYLE,
  getFontCssStack,
  HorizontalAlign,
  StylePresetId,
  SUBTITLE_FONTS,
  SUBTITLE_STYLE_PRESETS,
  SubtitleStyleConfig,
  VerticalPos,
} from '../../lib/subtitleStyle'
import { SubtitleSegment } from '../../lib/api'
import { Badge, Button, Input, Label, Select, Switch } from '../ui/primitives'

interface Props {
  style: SubtitleStyleConfig
  onChange: (next: SubtitleStyleConfig, immediate?: boolean) => void
  onReset: () => void
  onBack?: () => void
  saveStatus?: 'saved' | 'saving' | 'error'
  selectedSegment?: SubtitleSegment | null
  applyScope?: 'project' | 'segment'
  onChangeApplyScope?: (scope: 'project' | 'segment') => void
  onResetSegmentOverride?: (segId: string) => void
  autoScaledFromFontSize?: number | null
}

const SliderRow: React.FC<{
  label: string
  valueText: string
  min: number
  max: number
  step?: number
  value: number
  onChange: (val: number) => void
}> = ({ label, valueText, min, max, step = 1, value, onChange }) => (
  <div>
    <div className="mb-1 flex items-center justify-between text-[11px]">
      <span className="text-slate-300">{label}</span>
      <span className="font-mono text-slate-400">{valueText}</span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
      className="w-full cursor-pointer accent-[#315EFB]"
    />
  </div>
)

export const SubtitleStyleEditor: React.FC<Props> = ({
  style,
  onChange,
  onReset,
  onBack,
  saveStatus = 'saved',
  selectedSegment = null,
  applyScope = 'project',
  onChangeApplyScope,
  onResetSegmentOverride,
  autoScaledFromFontSize = null,
}) => {
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const [bgDetailsOpen, setBgDetailsOpen] = useState(false)

  const update = (patch: Partial<SubtitleStyleConfig>, markCustom = true, immediate = false) => {
    onChange(
      {
        ...style,
        ...patch,
        preset: markCustom ? 'custom' : patch.preset || style.preset,
      },
      immediate
    )
  }

  const applyPreset = (presetId: StylePresetId) => {
    const preset = SUBTITLE_STYLE_PRESETS[presetId]
    if (!preset) return
    if (style.maskEnabled) {
      const {
        backgroundEnabled: _bgEn,
        maskEnabled: _mEn,
        bgColorHex: _bgCol,
        bgOpacity: _bgOp,
        bgRadius: _bgRad,
        bgPaddingX: _px,
        bgPaddingY: _py,
        maskAutoLayout: _mal,
        maskAutoSize: _mas,
        ...textOnlyPatch
      } = preset.patch
      onChange(
        {
          ...style,
          ...textOnlyPatch,
          preset: presetId,
          maskEnabled: true,
          backgroundEnabled: false,
        },
        true
      )
      return
    }
    onChange(
      {
        ...style,
        ...preset.patch,
        preset: presetId,
      },
      true
    )
  }

  const bgMode: 'off' | 'box' | 'mask' = style.maskEnabled
    ? 'mask'
    : style.backgroundEnabled
      ? 'box'
      : 'off'

  const setBackgroundMode = (mode: 'off' | 'box' | 'mask') => {
    if (mode === 'off') {
      update({ maskEnabled: false, backgroundEnabled: false }, true, true)
      return
    }
    if (mode === 'box') {
      const switchFromMaskDefault = style.maskEnabled && style.bgColorHex.toUpperCase() === '#000000' && style.bgOpacity === 1
      update(
        {
          maskEnabled: false,
          backgroundEnabled: true,
          bgColorHex: switchFromMaskDefault ? '#0B0C10' : style.bgColorHex,
          bgOpacity: switchFromMaskDefault ? 0.78 : style.bgOpacity,
        },
        true,
        true
      )
      return
    }
    const keepCustomBg =
      style.bgColorHex &&
      style.bgColorHex.toUpperCase() !== '#0B0C10' &&
      style.bgColorHex.toUpperCase() !== '#080808' &&
      !(style.bgColorHex.toUpperCase() === '#000000' && style.bgOpacity < 0.9)
    update(
      {
        maskEnabled: true,
        backgroundEnabled: false,
        bgColorHex: keepCustomBg ? style.bgColorHex : '#000000',
        bgOpacity: keepCustomBg ? style.bgOpacity : 1.0,
      },
      true,
      true
    )
  }

  const handleResetMaskAuto = () => {
    update(
      {
        maskAutoLayout: true,
        maskAutoSize: true,
        maskFixedWidthPct: null,
        maskFixedHeightPx: null,
        maskMaxWidthPct: 94,
        maskMaxHeightPct: 38,
        maskMinFontSize: 22,
        bgColorHex: '#000000',
        bgOpacity: 1.0,
        bgPaddingX: 14,
        bgPaddingY: 8,
        bgRadius: 6,
        posX: null,
        posY: null,
      },
      true,
      true
    )
  }

  const regionTag =
    selectedSegment?.region_id && selectedSegment.region_id !== 'default'
      ? ` · ${selectedSegment.region_id}`
      : ''

  return (
    <div className="space-y-4 text-xs">
      {/* Single unified header — zero duplicate titles or buttons */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232734] pb-3">
        <div className="flex min-w-0 items-center gap-2">
          {onBack && (
            <button
              type="button"
              onClick={onBack}
              className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[#252B3B] bg-[#0E1016] text-slate-300 transition-colors hover:border-slate-500 hover:text-white"
              title="Quay lại danh sách phụ đề"
              aria-label="Quay lại danh sách phụ đề"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
          )}
          <span className="truncate text-sm font-semibold text-white">Giao diện phụ đề</span>
          <Badge tone={saveStatus === 'error' ? 'danger' : saveStatus === 'saving' ? 'accent' : 'success'}>
            {saveStatus === 'saving' ? 'Đang lưu...' : saveStatus === 'error' ? 'Lỗi lưu' : 'Đã lưu'}
          </Badge>
        </div>

        <Button
          size="sm"
          variant="ghost"
          onClick={onReset}
          title="Đưa giao diện phụ đề về mặc định"
          className="px-2 text-[11px] text-slate-300 hover:text-white"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Mặc định
        </Button>
      </div>

      {/* Scope toggle */}
      {selectedSegment && onChangeApplyScope && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#232734] bg-[#0E1016] p-1 text-[11px]">
          <div className="flex flex-1 gap-1">
            <button
              type="button"
              onClick={() => onChangeApplyScope('project')}
              className={`flex-1 rounded-md px-2.5 py-1.5 font-medium transition-colors ${
                applyScope === 'project'
                  ? 'bg-[#315EFB] text-white'
                  : 'text-slate-400 hover:bg-[#171B26] hover:text-white'
              }`}
            >
              Cả dự án
            </button>
            <button
              type="button"
              onClick={() => onChangeApplyScope('segment')}
              className={`flex-1 rounded-md px-2.5 py-1.5 font-medium transition-colors ${
                applyScope === 'segment'
                  ? 'bg-[#315EFB] text-white'
                  : 'text-slate-400 hover:bg-[#171B26] hover:text-white'
              }`}
            >
              Riêng câu #{selectedSegment.segment_index}{regionTag}
            </button>
          </div>
          {selectedSegment.style_override && onResetSegmentOverride && (
            <button
              type="button"
              onClick={() => onResetSegmentOverride(selectedSegment.id)}
              className="px-2 text-[11px] font-medium text-amber-300 hover:underline"
            >
              Bỏ riêng
            </button>
          )}
        </div>
      )}

      {/* Presets */}
      <div className="space-y-1.5">
        <Label className="text-[11px] text-slate-400">Mẫu nhanh</Label>
        <div className="flex flex-wrap gap-1.5">
          {(Object.keys(SUBTITLE_STYLE_PRESETS) as StylePresetId[]).map((pid) => {
            const p = SUBTITLE_STYLE_PRESETS[pid]
            const active = style.preset === pid
            return (
              <button
                key={pid}
                type="button"
                title={p.description}
                onClick={() => applyPreset(pid)}
                className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition-colors ${
                  active
                    ? 'border-[#315EFB] bg-[#315EFB]/20 text-white'
                    : 'border-[#252B3B] bg-[#0E1016] text-slate-300 hover:border-slate-500 hover:text-white'
                }`}
              >
                <Sparkles className="h-3 w-3 text-[#7BA0FF]" />
                {p.label}
              </button>
            )
          })}
        </div>
      </div>

      {/* Essential Typography & Colors */}
      <div className="grid grid-cols-1 gap-3 rounded-xl border border-[#232734] bg-[#0E1016] p-3.5 sm:grid-cols-2">
        <div className="sm:col-span-2">
          <Label>Font chữ</Label>
          <Select value={style.fontName} onChange={(e) => update({ fontName: e.target.value })}>
            <optgroup label="Font Hệ thống Windows">
              {SUBTITLE_FONTS.filter((f) => f.category === 'system').map((f) => (
                <option key={f.value} value={f.value}>
                  {f.label}
                </option>
              ))}
            </optgroup>
            <optgroup label="Font Ứng dụng (Web & Subtitle)">
              {SUBTITLE_FONTS.filter((f) => f.category === 'app').map((f) => (
                <option key={f.value} value={f.value}>
                  {f.label}
                </option>
              ))}
            </optgroup>
            <optgroup label="Font Đa ngữ / Tiếng Trung (CJK)">
              {SUBTITLE_FONTS.filter((f) => f.category === 'cjk').map((f) => (
                <option key={f.value} value={f.value}>
                  {f.label}
                </option>
              ))}
            </optgroup>
          </Select>
          <div
            className="mt-1.5 truncate rounded-md border border-[#1E2330] bg-[#0B0C10] px-2.5 py-1 text-[11px] text-slate-300"
            style={{
              fontFamily: getFontCssStack(style.fontName),
              fontWeight: style.bold ? 700 : 400,
              fontStyle: style.italic ? 'italic' : 'normal',
            }}
          >
            Tiếng Việt có dấu ă â đ ê ô ơ ư · 中文 123
          </div>
        </div>

        <div>
          <Label className="flex flex-wrap items-center gap-1.5">
            <span>Cỡ chữ</span>
            {applyScope === 'segment' && autoScaledFromFontSize != null && autoScaledFromFontSize !== style.fontSize && (
              <span className="rounded bg-[#315EFB]/20 px-1.5 py-0.5 text-[10px] font-normal text-[#9BB7FF]">
                Tự co từ {autoScaledFromFontSize}px
              </span>
            )}
            {applyScope === 'segment' && style.manualFontSize && (
              <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-normal text-amber-200">
                Riêng
              </span>
            )}
          </Label>
          <div className="flex items-center gap-2">
            <input
              type="range"
              min={12}
              max={84}
              value={style.fontSize}
              onChange={(e) => update({ fontSize: Number(e.target.value) })}
              className="flex-1 cursor-pointer accent-[#315EFB]"
            />
            <Input
              type="number"
              min={10}
              max={96}
              className="h-8 w-16 text-center font-mono text-[11px]"
              value={style.fontSize}
              onChange={(e) => update({ fontSize: Math.max(10, Math.min(96, Number(e.target.value) || 40)) })}
            />
          </div>
        </div>

        <div>
          <Label>Kiểu chữ</Label>
          <div className="flex gap-1.5">
            <button
              type="button"
              onClick={() => update({ bold: !style.bold }, true, true)}
              className={`flex h-8 flex-1 items-center justify-center gap-1 rounded-lg border text-[11px] font-medium transition-colors ${
                style.bold
                  ? 'border-[#315EFB] bg-[#315EFB]/20 text-white'
                  : 'border-[#252B3B] bg-[#0B0C10] text-slate-400 hover:text-white'
              }`}
            >
              <Bold className="h-3.5 w-3.5" /> Đậm
            </button>
            <button
              type="button"
              onClick={() => update({ italic: !style.italic }, true, true)}
              className={`flex h-8 flex-1 items-center justify-center gap-1 rounded-lg border text-[11px] font-medium transition-colors ${
                style.italic
                  ? 'border-[#315EFB] bg-[#315EFB]/20 text-white'
                  : 'border-[#252B3B] bg-[#0B0C10] text-slate-400 hover:text-white'
              }`}
            >
              <Italic className="h-3.5 w-3.5" /> Nghiêng
            </button>
          </div>
        </div>

        <div>
          <Label>Màu chữ</Label>
          <div className="flex items-center gap-2">
            <Input
              type="color"
              className="h-8 w-11 p-0.5"
              value={style.primaryColorHex}
              onChange={(e) => update({ primaryColorHex: e.target.value })}
            />
            <Input
              className="h-8 flex-1 font-mono text-[11px]"
              value={style.primaryColorHex}
              onChange={(e) => update({ primaryColorHex: e.target.value })}
            />
          </div>
        </div>

        <div>
          <Label>Màu viền</Label>
          <div className="flex items-center gap-2">
            <Input
              type="color"
              className="h-8 w-11 p-0.5"
              value={style.outlineColorHex}
              onChange={(e) => update({ outlineColorHex: e.target.value })}
            />
            <Input
              className="h-8 flex-1 font-mono text-[11px]"
              value={style.outlineColorHex}
              onChange={(e) => update({ outlineColorHex: e.target.value })}
            />
          </div>
        </div>
      </div>

      {/* Background / Mask */}
      <div className="space-y-3 rounded-xl border border-[#232734] bg-[#0E1016] p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-medium text-white">Nền phụ đề</span>
          <div className="inline-flex rounded-lg border border-[#252B3B] bg-[#0B0C10] p-0.5 text-[11px]">
            {(
              [
                ['off', 'Tắt'],
                ['box', 'Hộp nền'],
                ['mask', 'Che chữ gốc'],
              ] as Array<['off' | 'box' | 'mask', string]>
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                onClick={() => setBackgroundMode(mode)}
                className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                  bgMode === mode
                    ? 'bg-[#315EFB] text-white'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {bgMode !== 'off' && (
          <div className="space-y-3 border-t border-[#1E2330] pt-3">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <Label>{bgMode === 'mask' ? 'Màu che' : 'Màu nền'}</Label>
                <div className="flex items-center gap-2">
                  <Input
                    type="color"
                    className="h-8 w-11 p-0.5"
                    value={style.bgColorHex}
                    onChange={(e) => update({ bgColorHex: e.target.value })}
                  />
                  <Input
                    className="h-8 flex-1 font-mono text-[11px]"
                    value={style.bgColorHex}
                    onChange={(e) => update({ bgColorHex: e.target.value })}
                  />
                </div>
              </div>
              <div className="pt-0.5">
                <SliderRow
                  label={bgMode === 'mask' ? 'Độ che phủ' : 'Độ đậm nền'}
                  valueText={`${Math.round(style.bgOpacity * 100)}%`}
                  min={bgMode === 'mask' ? 0.2 : 0}
                  max={1}
                  step={0.05}
                  value={style.bgOpacity}
                  onChange={(v) => update({ bgOpacity: v })}
                />
              </div>
            </div>

            <button
              type="button"
              onClick={() => setBgDetailsOpen((v) => !v)}
              className="flex w-full items-center justify-between rounded-lg border border-[#1E2330] bg-[#0B0C10] px-2.5 py-1.5 text-[11px] font-medium text-slate-300 transition-colors hover:border-[#2E3548] hover:text-white"
            >
              <span>Tinh chỉnh nền chi tiết</span>
              {bgDetailsOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>

            {bgDetailsOpen && (
              <div className="space-y-3 rounded-lg border border-[#1E2330] bg-[#0B0C10] p-3">
                {bgMode === 'mask' && (
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-1">
                    <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-200">
                      <label className="flex cursor-pointer items-center gap-1.5">
                        <input
                          type="checkbox"
                          checked={style.maskAutoLayout}
                          onChange={(e) => update({ maskAutoLayout: e.target.checked }, true, true)}
                        />
                        Tự co font / giãn ngang
                      </label>
                      <label className="flex cursor-pointer items-center gap-1.5">
                        <input
                          type="checkbox"
                          checked={style.maskAutoSize}
                          onChange={(e) => update({ maskAutoSize: e.target.checked }, true, true)}
                        />
                        Tự tính kích thước
                      </label>
                    </div>
                    <Button size="sm" variant="ghost" onClick={handleResetMaskAuto} className="px-2 text-[11px]">
                      <RotateCcw className="h-3 w-3" /> Auto
                    </Button>
                  </div>
                )}

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <SliderRow
                    label="Bo góc"
                    valueText={`${style.bgRadius}px`}
                    min={0}
                    max={24}
                    value={style.bgRadius}
                    onChange={(v) => update({ bgRadius: v })}
                  />
                  {bgMode === 'mask' && (
                    <SliderRow
                      label="Rộng tối đa"
                      valueText={`${style.maskMaxWidthPct}%`}
                      min={40}
                      max={100}
                      step={2}
                      value={style.maskMaxWidthPct}
                      onChange={(v) => update({ maskMaxWidthPct: v })}
                    />
                  )}
                  <SliderRow
                    label="Đệm ngang (X)"
                    valueText={`${style.bgPaddingX}px`}
                    min={2}
                    max={36}
                    value={style.bgPaddingX}
                    onChange={(v) => update({ bgPaddingX: v })}
                  />
                  <SliderRow
                    label="Đệm dọc (Y)"
                    valueText={`${style.bgPaddingY}px`}
                    min={2}
                    max={24}
                    value={style.bgPaddingY}
                    onChange={(v) => update({ bgPaddingY: v })}
                  />

                  {bgMode === 'mask' && (
                    <>
                      <SliderRow
                        label="Cỡ chữ nhỏ nhất khi tự co"
                        valueText={`${style.maskMinFontSize}px`}
                        min={10}
                        max={28}
                        value={style.maskMinFontSize}
                        onChange={(v) => update({ maskMinFontSize: v })}
                      />
                      <SliderRow
                        label="Chiều cao tối đa"
                        valueText={`${style.maskMaxHeightPct}%`}
                        min={15}
                        max={65}
                        value={style.maskMaxHeightPct}
                        onChange={(v) => update({ maskMaxHeightPct: v })}
                      />
                      {!style.maskAutoSize && (
                        <>
                          <div>
                            <Label>Rộng cố định (%)</Label>
                            <Input
                              type="number"
                              min={20}
                              max={100}
                              value={style.maskFixedWidthPct ?? 86}
                              onChange={(e) =>
                                update({ maskFixedWidthPct: Math.max(20, Math.min(100, Number(e.target.value) || 86)) })
                              }
                            />
                          </div>
                          <div>
                            <Label>Cao cố định (px)</Label>
                            <Input
                              type="number"
                              min={28}
                              max={300}
                              value={style.maskFixedHeightPx ?? 64}
                              onChange={(e) =>
                                update({ maskFixedHeightPx: Math.max(28, Math.min(300, Number(e.target.value) || 64)) })
                              }
                            />
                          </div>
                        </>
                      )}
                    </>
                  )}

                  {bgMode === 'box' && (
                    <>
                      <div className="flex items-center justify-between border-t border-[#1E2330] pt-2.5 sm:col-span-2">
                        <span className="text-[11px] text-slate-300">Nền riêng cho dòng phụ (song ngữ)</span>
                        <Switch
                          checked={style.bilingualSeparateBg}
                          onChange={(checked) => update({ bilingualSeparateBg: checked }, true, true)}
                        />
                      </div>
                      {style.bilingualSeparateBg && (
                        <>
                          <div>
                            <Label>Màu nền dòng phụ</Label>
                            <div className="flex items-center gap-2">
                              <Input
                                type="color"
                                className="h-8 w-11 p-0.5"
                                value={style.secondaryBgColorHex}
                                onChange={(e) => update({ secondaryBgColorHex: e.target.value })}
                              />
                              <Input
                                className="h-8 flex-1 font-mono text-[11px]"
                                value={style.secondaryBgColorHex}
                                onChange={(e) => update({ secondaryBgColorHex: e.target.value })}
                              />
                            </div>
                          </div>
                          <SliderRow
                            label="Độ đậm nền dòng phụ"
                            valueText={`${Math.round(style.secondaryBgOpacity * 100)}%`}
                            min={0}
                            max={1}
                            step={0.05}
                            value={style.secondaryBgOpacity}
                            onChange={(v) => update({ secondaryBgOpacity: v })}
                          />
                        </>
                      )}
                    </>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Position */}
      <div className="grid grid-cols-1 gap-3 rounded-xl border border-[#232734] bg-[#0E1016] p-3.5 sm:grid-cols-2">
        <div>
          <Label>Vị trí dọc</Label>
          <div className="grid grid-cols-3 gap-1">
            {(
              [
                ['top', 'Trên'],
                ['middle', 'Giữa'],
                ['bottom', 'Dưới'],
              ] as Array<[VerticalPos, string]>
            ).map(([val, lbl]) => (
              <button
                key={val}
                type="button"
                onClick={() => update({ verticalPos: val, posX: null, posY: null }, true, true)}
                className={`rounded-md border py-1.5 text-[11px] font-medium transition-colors ${
                  style.verticalPos === val && style.posY == null
                    ? 'border-[#315EFB] bg-[#315EFB]/20 text-white'
                    : 'border-[#252B3B] bg-[#0B0C10] text-slate-400 hover:text-white'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div>
          <Label>Căn ngang</Label>
          <div className="grid grid-cols-3 gap-1">
            {(
              [
                ['left', 'Trái'],
                ['center', 'Giữa'],
                ['right', 'Phải'],
              ] as Array<[HorizontalAlign, string]>
            ).map(([val, lbl]) => (
              <button
                key={val}
                type="button"
                onClick={() => update({ horizontalAlign: val }, true, true)}
                className={`rounded-md border py-1.5 text-[11px] font-medium transition-colors ${
                  style.horizontalAlign === val
                    ? 'border-[#315EFB] bg-[#315EFB]/20 text-white'
                    : 'border-[#252B3B] bg-[#0B0C10] text-slate-400 hover:text-white'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Collapsible Advanced Settings */}
      <div className="rounded-xl border border-[#232734] bg-[#0E1016]">
        <button
          type="button"
          onClick={() => setAdvancedOpen((v) => !v)}
          className="flex w-full items-center justify-between px-3.5 py-2.5 text-[11px] font-medium text-slate-300 transition-colors hover:text-white"
        >
          <span>Tùy chọn nâng cao (Viền, bóng, song ngữ, khoảng cách)</span>
          {advancedOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
        </button>

        {advancedOpen && (
          <div className="grid grid-cols-1 gap-3 border-t border-[#1E2330] p-3.5 sm:grid-cols-2">
            <SliderRow
              label="Độ dày viền"
              valueText={`${style.outlineWidth}px`}
              min={0}
              max={6}
              step={0.5}
              value={style.outlineWidth}
              onChange={(v) => update({ outlineWidth: v })}
            />
            <SliderRow
              label="Độ bóng đổ"
              valueText={`${style.shadowDepth}`}
              min={0}
              max={5}
              step={0.5}
              value={style.shadowDepth}
              onChange={(v) => update({ shadowDepth: v })}
            />
            <SliderRow
              label="Cách cạnh dọc"
              valueText={`${style.marginV}px`}
              min={4}
              max={180}
              value={style.marginV}
              onChange={(v) => update({ marginV: v })}
            />
            <SliderRow
              label="Cách cạnh ngang"
              valueText={`${style.marginH}px`}
              min={4}
              max={150}
              value={style.marginH}
              onChange={(v) => update({ marginH: v })}
            />
            <SliderRow
              label="Giãn dòng"
              valueText={style.lineSpacing.toFixed(2)}
              min={1.0}
              max={2.0}
              step={0.05}
              value={style.lineSpacing}
              onChange={(v) => update({ lineSpacing: v })}
            />
            <SliderRow
              label="Độ rộng chữ tối đa"
              valueText={`${style.maxWidthPercent}%`}
              min={40}
              max={100}
              step={2}
              value={style.maxWidthPercent}
              onChange={(v) => update({ maxWidthPercent: v, maskMaxWidthPct: v })}
            />

            <div>
              <Label>Màu chữ dòng phụ (song ngữ)</Label>
              <div className="flex items-center gap-2">
                <Input
                  type="color"
                  className="h-8 w-11 p-0.5"
                  value={style.secondaryTextColorHex}
                  onChange={(e) => update({ secondaryTextColorHex: e.target.value })}
                />
                <Input
                  className="h-8 flex-1 font-mono text-[11px]"
                  value={style.secondaryTextColorHex}
                  onChange={(e) => update({ secondaryTextColorHex: e.target.value })}
                />
              </div>
            </div>

            <div>
              <Label>Thứ tự dòng song ngữ</Label>
              <Select
                value={style.bilingualOrder}
                onChange={(e) => update({ bilingualOrder: e.target.value as BilingualOrder }, false, true)}
              >
                <option value="translated_first">Tiếng Việt trên — Gốc dưới</option>
                <option value="original_first">Gốc trên — Tiếng Việt dưới</option>
              </Select>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export { DEFAULT_SUBTITLE_STYLE }
