import React, { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Check, Eye, EyeOff, Mic, Pencil, RotateCcw, Search, Trash2, Volume2, X } from 'lucide-react'
import { api, TTSVoiceProfile } from '../../lib/api'
import { Badge, Button, Input, Label, Modal, Select } from '../ui/primitives'

interface VoiceLibraryModalProps {
  open: boolean
  onClose: () => void
  projectId: string
  providerId: string
  voices: TTSVoiceProfile[]
  defaultVoiceId?: string
  supportsLocalCloning?: boolean
  supportsZipImport?: boolean
  previewAudioUrl: string | null
  previewLabel: string
  previewPending?: boolean
  onPreviewVoice: (voice: TTSVoiceProfile) => void
  onSelectDefaultVoice: (voiceId: string) => void
  onOpenCloneModal: () => void
  onRefreshVoices: () => void
  onNotice?: (msg: string) => void
  onError?: (msg: string) => void
}

const GENDER_LABEL: Record<string, string> = {
  male: 'Nam',
  female: 'Nữ',
  neutral: 'Trung tính',
  unknown: 'Chưa phân loại',
}

const AGE_LABEL: Record<string, string> = {
  child: 'Trẻ em',
  young: 'Thanh niên',
  middle_aged: 'Trung niên',
  elderly: 'Lớn tuổi',
  unknown: 'Chưa phân loại',
}

const STYLE_LABEL: Record<string, string> = {
  natural: 'Tự nhiên',
  narration: 'Thuyết minh',
  storytelling: 'Kể chuyện',
  authoritative: 'Chính luận / Tin tức',
  gentle: 'Nhẹ nhàng',
  humorous: 'Hài hước',
  expressive: 'Biểu cảm',
}

const TONE_LABEL: Record<string, string> = {
  low: 'Trầm',
  medium: 'Trung',
  high: 'Cao',
  bright: 'Sáng',
  husky: 'Khàn',
  warm: 'Ấm',
}

const ALL_STYLES = Object.keys(STYLE_LABEL)
const ALL_TONES = Object.keys(TONE_LABEL)

export function VoiceLibraryModal({
  open,
  onClose,
  projectId,
  providerId,
  voices,
  defaultVoiceId,
  supportsLocalCloning,
  previewAudioUrl,
  previewLabel,
  previewPending,
  onPreviewVoice,
  onSelectDefaultVoice,
  onOpenCloneModal,
  onRefreshVoices,
  onNotice,
  onError,
}: VoiceLibraryModalProps) {
  const [search, setSearch] = useState('')
  const [genderFilter, setGenderFilter] = useState<'all' | 'male' | 'female' | 'neutral' | 'unknown'>('all')
  const [ageFilter, setAgeFilter] = useState<'all' | 'child' | 'young' | 'middle_aged' | 'elderly' | 'unknown'>('all')
  const [styleFilter, setStyleFilter] = useState<string>('all')
  const [sourceFilter, setSourceFilter] = useState<'all' | 'PRESET' | 'CLONED'>('all')
  const [showHidden, setShowHidden] = useState(false)

  const [editingVoiceId, setEditingVoiceId] = useState<string | null>(null)
  const [draftDesc, setDraftDesc] = useState('')
  const [draftGender, setDraftGender] = useState('unknown')
  const [draftAge, setDraftAge] = useState('unknown')
  const [draftStyles, setDraftStyles] = useState<string[]>([])
  const [draftTones, setDraftTones] = useState<string[]>([])

  const { data: allVoicesRes, refetch: refetchWithHidden } = useQuery({
    queryKey: ['dubbing-voices-all', providerId, projectId, showHidden],
    queryFn: () =>
      api.listDubbingVoices({
        provider_id: providerId,
        project_id: projectId,
        include_disabled: true,
      }),
    enabled: open && showHidden,
  })

  const sourceVoices = showHidden ? (allVoicesRes?.voices || voices) : voices

  const filteredVoices = useMemo(() => {
    const q = search.trim().toLowerCase()
    return sourceVoices.filter((v) => {
      if (sourceFilter !== 'all' && v.voice_type !== sourceFilter) return false
      const g = (v.gender || 'unknown').toLowerCase()
      if (genderFilter !== 'all' && g !== genderFilter) return false
      const a = (v.age_group || 'unknown').toLowerCase()
      if (ageFilter !== 'all' && a !== ageFilter) return false
      if (styleFilter !== 'all') {
        const stList = (v.style || []).map((s) => s.toLowerCase())
        if (!stList.includes(styleFilter.toLowerCase())) return false
      }
      if (q) {
        const hay = `${v.display_name} ${v.voice_id} ${v.description || ''} ${(v.style || []).join(' ')} ${(v.voice_tone || []).join(' ')}`.toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
  }, [sourceVoices, search, genderFilter, ageFilter, styleFilter, sourceFilter])

  const openEditor = (v: TTSVoiceProfile) => {
    setEditingVoiceId(v.voice_id)
    setDraftDesc(v.description || '')
    setDraftGender((v.gender || 'unknown').toLowerCase())
    setDraftAge((v.age_group || 'unknown').toLowerCase())
    setDraftStyles(Array.isArray(v.style) ? [...v.style] : [])
    setDraftTones(Array.isArray(v.voice_tone) ? [...v.voice_tone] : [])
  }

  const handleSaveMetadata = async (voiceId: string) => {
    try {
      await api.updateDubbingVoiceMetadata(voiceId, {
        description: draftDesc,
        gender: draftGender,
        age_group: draftAge,
        style: draftStyles,
        voice_tone: draftTones,
      })
      setEditingVoiceId(null)
      onRefreshVoices()
      if (showHidden) refetchWithHidden()
      onNotice?.(`Đã cập nhật thông tin giọng "${voiceId}" (dùng cho tự động chọn giọng cục bộ).`)
    } catch (err: any) {
      onError?.(err?.message || 'Không thể cập nhật thông tin giọng.')
    }
  }

  const handleDeleteClone = async (v: TTSVoiceProfile) => {
    if (!window.confirm(`Xóa giọng clone "${v.display_name}"?`)) return
    try {
      await api.deleteDubbingVoice(v.voice_id, false)
      onRefreshVoices()
      onNotice?.(`Đã xóa giọng clone "${v.display_name}".`)
    } catch (err: any) {
      const msg = String(err?.message || '')
      if (msg.includes('requires_confirmation') || msg.includes('đang được sử dụng')) {
        if (window.confirm(`Giọng "${v.display_name}" đang được dùng trong dự án. Vẫn xóa và tự chuyển về giọng mặc định 'Hải Đăng'?`)) {
          try {
            await api.deleteDubbingVoice(v.voice_id, true)
            onRefreshVoices()
            onNotice?.(`Đã xóa "${v.display_name}" và chuyển các người nói liên quan về 'Hải Đăng'.`)
          } catch (err2: any) {
            onError?.(err2?.message || 'Không thể xóa giọng clone.')
          }
        }
      } else {
        onError?.(msg || 'Không thể xóa giọng clone.')
      }
    }
  }

  const toggleArr = (arr: string[], item: string, setter: (v: string[]) => void) => {
    setter(arr.includes(item) ? arr.filter((x) => x !== item) : [...arr, item])
  }

  return (
    <Modal
      open={open}
      onClose={onClose}
      title={`Kho giọng đọc (${voices.length} giọng · ${providerId})`}
      maxWidth="max-w-5xl"
    >
      <div className="space-y-4 text-xs">
        <div className="text-[11px] text-slate-400">
          Mặc định dự án ưu tiên tiếng Việt phổ thông miền Bắc (<span className="text-slate-200">Hải Đăng</span>). Kho giọng vẫn giữ toàn bộ 25 preset &amp; giọng Clone — không lọc hay chấm điểm theo vùng miền.
        </div>

        {/* Filter & Action Toolbar (NO accent filter per spec) */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 flex-1 min-w-[260px]">
            <div className="relative flex-1 min-w-[160px] max-w-xs">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
              <Input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Tìm tên giọng, phong cách, mô tả..."
                className="pl-8 h-8 text-xs"
              />
            </div>

            <Select
              className="h-8 w-36 text-xs"
              value={genderFilter}
              onChange={(e) => setGenderFilter(e.target.value as any)}
              aria-label="Lọc theo giới tính"
            >
              <option value="all">Mọi giới tính</option>
              <option value="male">Nam</option>
              <option value="female">Nữ</option>
              <option value="neutral">Trung tính</option>
              <option value="unknown">Chưa phân loại</option>
            </Select>

            <Select
              className="h-8 w-36 text-xs"
              value={ageFilter}
              onChange={(e) => setAgeFilter(e.target.value as any)}
              aria-label="Lọc theo nhóm tuổi"
            >
              <option value="all">Mọi nhóm tuổi</option>
              <option value="child">Trẻ em</option>
              <option value="young">Thanh niên</option>
              <option value="middle_aged">Trung niên</option>
              <option value="elderly">Lớn tuổi</option>
              <option value="unknown">Chưa phân loại</option>
            </Select>

            <Select
              className="h-8 w-36 text-xs"
              value={styleFilter}
              onChange={(e) => setStyleFilter(e.target.value)}
              aria-label="Lọc theo phong cách"
            >
              <option value="all">Mọi phong cách</option>
              {ALL_STYLES.map((s) => (
                <option key={s} value={s}>{STYLE_LABEL[s]}</option>
              ))}
            </Select>

            <Select
              className="h-8 w-32 text-xs"
              value={sourceFilter}
              onChange={(e) => setSourceFilter(e.target.value as any)}
              aria-label="Lọc theo nguồn giọng"
            >
              <option value="all">Mọi nguồn</option>
              <option value="PRESET">VieNeu</option>
              <option value="CLONED">Clone</option>
            </Select>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              variant={showHidden ? 'secondary' : 'outline'}
              onClick={() => setShowHidden((v) => !v)}
              title="Hiện các giọng đã ẩn khỏi kho để khôi phục nếu cần"
            >
              {showHidden ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              {showHidden ? 'Ẩn giọng đã ẩn' : 'Giọng đã ẩn'}
            </Button>

            <Button
              size="sm"
              onClick={onOpenCloneModal}
              disabled={!supportsLocalCloning}
            >
              <Mic className="h-3.5 w-3.5" /> Clone giọng mới
            </Button>
          </div>
        </div>

        {previewAudioUrl && (
          <div className="flex flex-wrap items-center gap-3 rounded-lg border border-[#315EFB]/35 bg-[#315EFB]/10 p-2.5">
            <span className="font-medium text-[#9BB7FF]">Đang nghe thử: {previewLabel}</span>
            <audio autoPlay controls src={previewAudioUrl} className="h-8 flex-1 min-w-[220px]" />
          </div>
        )}

        {filteredVoices.length === 0 ? (
          <div className="rounded-xl border border-[#232734] bg-[#0B0C10] p-6 text-center text-slate-400">
            Không tìm thấy giọng nào khớp với bộ lọc hiện tại.
          </div>
        ) : (
          <div className="grid max-h-[56vh] grid-cols-1 gap-2.5 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-3">
            {filteredVoices.map((v) => {
              const isDefault = defaultVoiceId === v.voice_id
              const isHidden = Boolean(v.is_disabled)
              const isEditing = editingVoiceId === v.voice_id
              const genderKey = (v.gender || 'unknown').toLowerCase()
              const ageKey = (v.age_group || 'unknown').toLowerCase()
              const toneList = v.voice_tone || []
              const styleList = v.style || []

              return (
                <div
                  key={`${v.provider_id}-${v.voice_id}`}
                  className={`rounded-xl border p-3 flex flex-col justify-between gap-2.5 transition-colors ${
                    isHidden
                      ? 'border-rose-500/30 bg-[#0B0C10]/60 opacity-65'
                      : isDefault
                        ? 'border-[#315EFB] bg-[#315EFB]/10'
                        : 'border-[#232734] bg-[#0B0C10]'
                  }`}
                >
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-white truncate">{v.display_name}</span>
                      <div className="flex items-center gap-1 shrink-0">
                        <Badge tone={v.voice_type === 'CLONED' ? 'accent' : 'neutral'}>
                          {v.voice_type === 'CLONED' ? 'Clone' : 'VieNeu'}
                        </Badge>
                        {isDefault && <Badge tone="success">Mặc định</Badge>}
                        {isHidden && <Badge tone="danger">Đã ẩn</Badge>}
                      </div>
                    </div>

                    {isEditing ? (
                      <div className="space-y-2 rounded-lg border border-[#232734] bg-[#0E1016] p-2">
                        <div className="grid grid-cols-2 gap-1.5">
                          <div>
                            <Label className="text-[10px]">Giới tính</Label>
                            <Select className="h-7 text-[11px]" value={draftGender} onChange={(e) => setDraftGender(e.target.value)}>
                              <option value="male">Nam</option>
                              <option value="female">Nữ</option>
                              <option value="neutral">Trung tính</option>
                              <option value="unknown">Chưa phân loại</option>
                            </Select>
                          </div>
                          <div>
                            <Label className="text-[10px]">Nhóm tuổi</Label>
                            <Select className="h-7 text-[11px]" value={draftAge} onChange={(e) => setDraftAge(e.target.value)}>
                              <option value="unknown">Chưa phân loại</option>
                              <option value="child">Trẻ em</option>
                              <option value="young">Thanh niên</option>
                              <option value="middle_aged">Trung niên</option>
                              <option value="elderly">Lớn tuổi</option>
                            </Select>
                          </div>
                        </div>
                        <div>
                          <Label className="text-[10px]">Chất giọng</Label>
                          <div className="flex flex-wrap gap-1 mt-0.5">
                            {ALL_TONES.map((t) => (
                              <button
                                key={t}
                                type="button"
                                onClick={() => toggleArr(draftTones, t, setDraftTones)}
                                className={`px-1.5 py-0.5 rounded text-[10px] border cursor-pointer ${
                                  draftTones.includes(t)
                                    ? 'border-[#315EFB] bg-[#315EFB]/25 text-white'
                                    : 'border-[#232734] text-slate-400 hover:text-white'
                                }`}
                              >
                                {TONE_LABEL[t]}
                              </button>
                            ))}
                          </div>
                        </div>
                        <div>
                          <Label className="text-[10px]">Phong cách</Label>
                          <div className="flex flex-wrap gap-1 mt-0.5">
                            {ALL_STYLES.map((s) => (
                              <button
                                key={s}
                                type="button"
                                onClick={() => toggleArr(draftStyles, s, setDraftStyles)}
                                className={`px-1.5 py-0.5 rounded text-[10px] border cursor-pointer ${
                                  draftStyles.includes(s)
                                    ? 'border-[#315EFB] bg-[#315EFB]/25 text-white'
                                    : 'border-[#232734] text-slate-400 hover:text-white'
                                }`}
                              >
                                {STYLE_LABEL[s]}
                              </button>
                            ))}
                          </div>
                        </div>
                        <Input
                          value={draftDesc}
                          onChange={(e) => setDraftDesc(e.target.value)}
                          placeholder="Ghi chú chất giọng..."
                          className="h-7 text-[11px]"
                        />
                        <div className="flex justify-end gap-1">
                          <Button size="sm" variant="primary" onClick={() => handleSaveMetadata(v.voice_id)}>
                            <Check className="h-3 w-3" /> Lưu
                          </Button>
                          <Button size="sm" variant="ghost" onClick={() => setEditingVoiceId(null)}>
                            <X className="h-3 w-3" />
                          </Button>
                        </div>
                      </div>
                    ) : (
                      <div className="space-y-1.5">
                        <div className="flex flex-wrap items-center gap-1 text-[10px]">
                          <span className="rounded bg-white/5 px-1.5 py-0.5 text-slate-300">
                            {GENDER_LABEL[genderKey] || 'Chưa phân loại'}
                          </span>
                          <span className="rounded bg-white/5 px-1.5 py-0.5 text-slate-400">
                            Tuổi: {AGE_LABEL[ageKey] || 'Chưa phân loại'}
                          </span>
                          {toneList.map((t) => (
                            <span key={t} className="rounded bg-[#315EFB]/15 px-1.5 py-0.5 text-[#9BB7FF]">
                              {TONE_LABEL[t] || t}
                            </span>
                          ))}
                          {styleList.map((s) => (
                            <span key={s} className="rounded bg-emerald-500/10 px-1.5 py-0.5 text-emerald-300">
                              {STYLE_LABEL[s] || s}
                            </span>
                          ))}
                        </div>
                        {v.description && (
                          <div className="text-[11px] text-slate-400 line-clamp-2">{v.description}</div>
                        )}
                      </div>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-1.5 pt-1">
                    <div className="flex items-center gap-1">
                      <Button
                        size="sm"
                        variant="outline"
                        disabled={previewPending}
                        onClick={() => onPreviewVoice(v)}
                      >
                        <Volume2 className="h-3 w-3" /> Nghe thử
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        title="Chỉnh sửa metadata (giới tính, nhóm tuổi, chất giọng, phong cách)"
                        onClick={() => openEditor(v)}
                      >
                        <Pencil className="h-3 w-3" />
                      </Button>
                    </div>

                    <div className="flex items-center gap-1">
                      {!isDefault && !isHidden && (
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={() => onSelectDefaultVoice(v.voice_id)}
                        >
                          Chọn mặc định
                        </Button>
                      )}

                      {v.voice_type === 'CLONED' ? (
                        <Button
                          size="sm"
                          variant="danger"
                          title={`Xóa giọng clone ${v.display_name}`}
                          onClick={() => handleDeleteClone(v)}
                        >
                          <Trash2 className="h-3 w-3" />
                        </Button>
                      ) : isHidden ? (
                        <Button
                          size="sm"
                          variant="secondary"
                          title="Khôi phục giọng này"
                          onClick={async () => {
                            await api.restoreDubbingVoice(v.voice_id)
                            onRefreshVoices()
                            refetchWithHidden()
                          }}
                        >
                          <RotateCcw className="h-3 w-3" />
                        </Button>
                      ) : (
                        !isDefault && (
                          <Button
                            size="sm"
                            variant="outline"
                            title="Ẩn giọng này khỏi danh sách"
                            onClick={async () => {
                              await api.hideDubbingVoice(v.voice_id)
                              onRefreshVoices()
                              if (showHidden) refetchWithHidden()
                            }}
                          >
                            <Trash2 className="h-3 w-3 text-rose-400" />
                          </Button>
                        )
                      )}
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>
    </Modal>
  )
}
