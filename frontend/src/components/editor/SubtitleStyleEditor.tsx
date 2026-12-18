import React from 'react'
import { Bold, Palette, Italic, RotateCcw, Sparkles } from 'lucide-react'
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
  saveStatus?: 'saved' | 'saving' | 'error'
  selectedSegment?: SubtitleSegment | null
  applyScope?: 'project' | 'segment'
  onChangeApplyScope?: (scope: 'project' | 'segment') => void
  onResetSegmentOverride?: (segId: string) => void
  autoScaledFromFontSize?: number | null
}

export const SubtitleStyleEditor: React.FC<Props> = ({
  style,
  onChange,
  onReset,
  saveStatus = 'saved',
  selectedSegment = null,
  applyScope = 'project',
  onChangeApplyScope,
  onResetSegmentOverride,
  autoScaledFromFontSize = null,
}) => {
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

  return (
    <div className="space-y-4 rounded-xl border border-[#232734] bg-[#12141B] p-4 text-xs">
      {/* Header & Presets */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232734] pb-3">
        <div className="flex items-center gap-2">
          <Palette className="h-4 w-4 text-[#7BA0FF]" />
          <span className="font-semibold text-white">Tùy chỉnh giao diện phụ đề (Live Style)</span>
          <Badge tone={saveStatus === 'error' ? 'danger' : saveStatus === 'saving' ? 'accent' : 'success'}>
            {saveStatus === 'saving' ? 'Đang lưu...' : saveStatus === 'error' ? 'Lỗi lưu' : 'Đã lưu theo dự án'}
          </Badge>
        </div>
        <Button size="sm" variant="outline" onClick={onReset}>
          <RotateCcw className="h-3.5 w-3.5" /> Reset Style mặc định
        </Button>
      </div>

      {/* Optional Region/Segment override scope selector when a segment is active */}
      {selectedSegment && onChangeApplyScope && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#232734] bg-[#0B0C10] px-3 py-2 text-[11px]">
          <div className="flex items-center gap-1.5">
            <span className="text-slate-400">Phạm vi chỉnh:</span>
            <button
              type="button"
              onClick={() => onChangeApplyScope('project')}
              className={`rounded px-2 py-0.5 font-medium ${
                applyScope === 'project' ? 'bg-[#315EFB] text-white' : 'bg-[#151924] text-slate-400 hover:text-white'
              }`}
            >
              Toàn bộ dự án
            </button>
            <button
              type="button"
              onClick={() => onChangeApplyScope('segment')}
              className={`rounded px-2 py-0.5 font-medium ${
                applyScope === 'segment' ? 'bg-[#315EFB] text-white' : 'bg-[#151924] text-slate-400 hover:text-white'
              }`}
            >
              Chỉ câu #{selectedSegment.segment_index} ({selectedSegment.region_id || 'default'})
            </button>
          </div>
          {selectedSegment.style_override && onResetSegmentOverride && (
            <button
              type="button"
              onClick={() => onResetSegmentOverride(selectedSegment.id)}
              className="text-amber-300 hover:underline"
            >
              Reset vùng này về chung
            </button>
          )}
        </div>
      )}

      {/* 1.5 Presets */}
      <div className="space-y-1.5">
        <Label>Preset nhanh (tự lưu thành Custom khi chỉnh thông số)</Label>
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
                    : 'border-[#252B3B] bg-[#0B0C10] text-slate-300 hover:border-slate-500 hover:text-white'
                }`}
              >
                <Sparkles className="h-3 w-3 text-[#7BA0FF]" />
                {p.label}
              </button>
            )
          })}
        </div>
      </div>

      {/* 1.1 Font & 1.2 Kích thước / Màu sắc */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="sm:col-span-2">
          <Label>Font chữ (hỗ trợ đầy đủ dấu Tiếng Việt &amp; Tiếng Trung)</Label>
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
            className="mt-1.5 rounded border border-[#232734] bg-[#0B0C10] px-2.5 py-1 text-[11px] text-slate-300"
            style={{
              fontFamily: getFontCssStack(style.fontName),
              fontWeight: style.bold ? 700 : 400,
              fontStyle: style.italic ? 'italic' : 'normal',
            }}
          >
            Kiểm tra hiển thị dấu: Tiếng Việt có dấu ă â đ ê ô ơ ư · 中文简体測試 123
          </div>
        </div>

        <div>
          <Label className="flex flex-wrap items-center gap-1.5">
            <span>Cỡ chữ ({style.fontSize}px)</span>
            {applyScope === 'segment' && autoScaledFromFontSize != null && autoScaledFromFontSize !== style.fontSize && (
              <span className="rounded bg-[#315EFB]/20 px-1.5 py-0.5 text-[10px] font-normal text-[#9BB7FF]">
                Tự co từ {autoScaledFromFontSize}px
              </span>
            )}
            {applyScope === 'segment' && style.manualFontSize && (
              <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-normal text-amber-200">
                Riêng câu này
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
              className="flex-1 accent-[#315EFB]"
            />
            <Input
              type="number"
              min={10}
              max={96}
              className="h-8 w-16 text-center"
              value={style.fontSize}
              onChange={(e) => update({ fontSize: Math.max(10, Math.min(96, Number(e.target.value) || 40)) })}
            />
          </div>
        </div>

        <div>
          <Label>Kiểu chữ (Đậm / Nghiêng)</Label>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => update({ bold: !style.bold }, true, true)}
              className={`flex flex-1 items-center justify-center gap-1 rounded-lg border py-1.5 font-medium ${
                style.bold
                  ? 'border-[#315EFB] bg-[#315EFB]/20 text-white'
                  : 'border-[#252B3B] bg-[#0B0C10] text-slate-400 hover:text-white'
              }`}
            >
              <Bold className="h-3.5 w-3.5" /> Đậm (Bold)
            </button>
            <button
              type="button"
              onClick={() => update({ italic: !style.italic }, true, true)}
              className={`flex flex-1 items-center justify-center gap-1 rounded-lg border py-1.5 font-medium ${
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
          <Label>Màu chữ chính</Label>
          <div className="flex items-center gap-2">
            <Input
              type="color"
              className="h-8 w-12 p-1"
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
          <Label>Màu chữ dòng phụ (Song ngữ)</Label>
          <div className="flex items-center gap-2">
            <Input
              type="color"
              className="h-8 w-12 p-1"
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
          <Label>Màu viền chữ</Label>
          <div className="flex items-center gap-2">
            <Input
              type="color"
              className="h-8 w-12 p-1"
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

        <div>
          <Label>Độ dày viền ({style.outlineWidth}px) &amp; Bóng ({style.shadowDepth})</Label>
          <div className="grid grid-cols-2 gap-2">
            <input
              type="range"
              min={0}
              max={6}
              step={0.5}
              value={style.outlineWidth}
              title="Độ dày viền"
              onChange={(e) => update({ outlineWidth: Number(e.target.value) })}
              className="accent-[#315EFB]"
            />
            <input
              type="range"
              min={0}
              max={5}
              step={0.5}
              value={style.shadowDepth}
              title="Độ bóng đổ"
              onChange={(e) => update({ shadowDepth: Number(e.target.value) })}
              className="accent-[#315EFB]"
            />
          </div>
        </div>
      </div>

      {/* 1.3 Nền phụ đề & Che phụ đề gốc (gộp 1 khối thống nhất) */}
      <div className="space-y-3 rounded-lg border border-[#315EFB]/30 bg-[#0B0C10] p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="font-semibold text-white">Nền phụ đề &amp; Che chữ gốc</div>
            <div className="text-[11px] text-slate-400">
              Chọn nền chữ thông thường hoặc nền đen tự động che sạch chữ hardsub gốc bên dưới.
            </div>
          </div>
          <div className="inline-flex rounded-lg border border-[#252B3B] bg-[#12151E] p-0.5 text-[11px]">
            {(
              [
                ['off', 'Tắt nền'],
                ['box', 'Nền chữ'],
                ['mask', 'Che chữ gốc (Tự động)'],
              ] as Array<['off' | 'box' | 'mask', string]>
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                onClick={() => setBackgroundMode(mode)}
                className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                  bgMode === mode
                    ? 'bg-[#315EFB] text-white shadow-sm'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {bgMode !== 'off' && (
          <div className="space-y-3 border-t border-[#1E2330] pt-2.5">
            {bgMode === 'mask' && (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-4">
                  <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-200">
                    <input
                      type="checkbox"
                      checked={style.maskAutoLayout}
                      onChange={(e) => update({ maskAutoLayout: e.target.checked }, true, true)}
                    />
                    Auto Layout (co font / giãn ngang tự động)
                  </label>
                  <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-200">
                    <input
                      type="checkbox"
                      checked={style.maskAutoSize}
                      onChange={(e) => update({ maskAutoSize: e.target.checked }, true, true)}
                    />
                    Tự tính kích thước W/H
                  </label>
                </div>
                <Button size="sm" variant="outline" onClick={handleResetMaskAuto}>
                  <RotateCcw className="h-3 w-3" /> Reset về Auto
                </Button>
              </div>
            )}

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <Label>{bgMode === 'mask' ? 'Màu nền che (Mask Color)' : 'Màu nền'}</Label>
                <div className="flex items-center gap-2">
                  <Input
                    type="color"
                    className="h-8 w-12 p-1"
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
              <div>
                <Label>
                  {bgMode === 'mask' ? 'Độ đục che phủ' : 'Độ đậm nền'} ({Math.round(style.bgOpacity * 100)}%)
                </Label>
                <input
                  type="range"
                  min={bgMode === 'mask' ? 0.2 : 0}
                  max={1}
                  step={0.05}
                  value={style.bgOpacity}
                  onChange={(e) => update({ bgOpacity: Number(e.target.value) })}
                  className="mt-2 w-full accent-[#315EFB]"
                />
              </div>

              {bgMode === 'mask' ? (
                <div>
                  <Label>Rộng tối đa ({style.maskMaxWidthPct}%) &amp; Bo góc ({style.bgRadius}px)</Label>
                  <div className="grid grid-cols-2 gap-2">
                    <input
                      type="range"
                      min={40}
                      max={100}
                      step={2}
                      value={style.maskMaxWidthPct}
                      onChange={(e) => update({ maskMaxWidthPct: Number(e.target.value) })}
                      className="accent-[#315EFB]"
                    />
                    <input
                      type="range"
                      min={0}
                      max={24}
                      step={1}
                      value={style.bgRadius}
                      onChange={(e) => update({ bgRadius: Number(e.target.value) })}
                      className="accent-[#315EFB]"
                    />
                  </div>
                </div>
              ) : (
                <div>
                  <Label>Bo góc nền ({style.bgRadius}px)</Label>
                  <input
                    type="range"
                    min={0}
                    max={24}
                    step={1}
                    value={style.bgRadius}
                    onChange={(e) => update({ bgRadius: Number(e.target.value) })}
                    className="mt-2 w-full accent-[#315EFB]"
                  />
                </div>
              )}

              <div>
                <Label>Đệm chữ-mép (X: {style.bgPaddingX} / Y: {style.bgPaddingY}px)</Label>
                <div className="mt-1 grid grid-cols-2 gap-2">
                  <input
                    type="range"
                    min={2}
                    max={36}
                    value={style.bgPaddingX}
                    onChange={(e) => update({ bgPaddingX: Number(e.target.value) })}
                    className="accent-[#315EFB]"
                  />
                  <input
                    type="range"
                    min={2}
                    max={24}
                    value={style.bgPaddingY}
                    onChange={(e) => update({ bgPaddingY: Number(e.target.value) })}
                    className="accent-[#315EFB]"
                  />
                </div>
              </div>

              {bgMode === 'mask' && (
                <>
                  <div>
                    <Label>Cỡ chữ nhỏ nhất khi tự co ({style.maskMinFontSize}px) &amp; Cao max ({style.maskMaxHeightPct}%)</Label>
                    <div className="grid grid-cols-2 gap-2">
                      <input
                        type="range"
                        min={10}
                        max={28}
                        step={1}
                        value={style.maskMinFontSize}
                        onChange={(e) => update({ maskMinFontSize: Number(e.target.value) })}
                        className="accent-[#315EFB]"
                      />
                      <input
                        type="range"
                        min={15}
                        max={65}
                        step={1}
                        value={style.maskMaxHeightPct}
                        onChange={(e) => update({ maskMaxHeightPct: Number(e.target.value) })}
                        className="accent-[#315EFB]"
                      />
                    </div>
                  </div>
                  {!style.maskAutoSize && (
                    <div className="grid grid-cols-2 gap-2">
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
                    </div>
                  )}
                </>
              )}

              {bgMode === 'box' && (
                <>
                  <div className="sm:col-span-2 flex items-center justify-between border-t border-[#1E2330] pt-2">
                    <span className="text-[11px] text-slate-300">Nền riêng cho từng dòng khi hiển thị song ngữ</span>
                    <Switch
                      checked={style.bilingualSeparateBg}
                      onChange={(checked) => update({ bilingualSeparateBg: checked }, true, true)}
                    />
                  </div>

                  {style.bilingualSeparateBg && (
                    <>
                      <div>
                        <Label>Màu nền dòng phụ (Song ngữ)</Label>
                        <div className="flex items-center gap-2">
                          <Input
                            type="color"
                            className="h-8 w-12 p-1"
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
                      <div>
                        <Label>Độ đậm nền dòng phụ ({Math.round(style.secondaryBgOpacity * 100)}%)</Label>
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.05}
                          value={style.secondaryBgOpacity}
                          onChange={(e) => update({ secondaryBgOpacity: Number(e.target.value) })}
                          className="mt-2 w-full accent-[#315EFB]"
                        />
                      </div>
                    </>
                  )}
                </>
              )}
            </div>
          </div>
        )}
      </div>

      {/* 1.4 Vị trí & bố cục */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div>
          <Label>Vị trí theo chiều dọc</Label>
          <div className="grid grid-cols-3 gap-1">
            {(
              [
                ['top', 'Phía trên'],
                ['middle', 'Chính giữa'],
                ['bottom', 'Dưới'],
              ] as Array<[VerticalPos, string]>
            ).map(([val, lbl]) => (
              <button
                key={val}
                type="button"
                onClick={() => update({ verticalPos: val, posX: null, posY: null }, true, true)}
                className={`rounded-md border py-1.5 text-[11px] font-medium ${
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
          <Label>Căn lề ngang</Label>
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
                className={`rounded-md border py-1.5 text-[11px] font-medium ${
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

        <div>
          <Label>Khoảng cách cạnh dọc ({style.marginV}px) / ngang ({style.marginH}px)</Label>
          <div className="grid grid-cols-2 gap-2">
            <input
              type="range"
              min={4}
              max={180}
              value={style.marginV}
              onChange={(e) => update({ marginV: Number(e.target.value) })}
              className="accent-[#315EFB]"
            />
            <input
              type="range"
              min={4}
              max={150}
              value={style.marginH}
              onChange={(e) => update({ marginH: Number(e.target.value) })}
              className="accent-[#315EFB]"
            />
          </div>
        </div>

        <div>
          <Label>Giãn dòng ({style.lineSpacing.toFixed(2)}) &amp; Độ rộng tối đa ({style.maxWidthPercent}%)</Label>
          <div className="grid grid-cols-2 gap-2">
            <input
              type="range"
              min={1.0}
              max={2.0}
              step={0.05}
              value={style.lineSpacing}
              onChange={(e) => update({ lineSpacing: Number(e.target.value) })}
              className="accent-[#315EFB]"
            />
            <input
              type="range"
              min={40}
              max={100}
              step={2}
              value={style.maxWidthPercent}
              onChange={(e) => update({ maxWidthPercent: Number(e.target.value), maskMaxWidthPct: Number(e.target.value) })}
              className="accent-[#315EFB]"
            />
          </div>
        </div>

        <div className="sm:col-span-2">
          <Label>Thứ tự dòng khi hiển thị Song ngữ</Label>
          <Select
            value={style.bilingualOrder}
            onChange={(e) => update({ bilingualOrder: e.target.value as BilingualOrder }, false, true)}
          >
            <option value="translated_first">Bản dịch Tiếng Việt ở trên — Bản gốc ở dưới</option>
            <option value="original_first">Bản gốc ở trên — Bản dịch Tiếng Việt ở dưới</option>
          </Select>
        </div>
      </div>

      <div className="text-[11px] text-slate-500">
        Mọi thay đổi được đồng bộ tức thì lên Video Preview, chế độ Toàn màn hình, file ASS và video burn-in khi xuất.
      </div>
    </div>
  )
}

export { DEFAULT_SUBTITLE_STYLE }
