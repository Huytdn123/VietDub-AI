import React, { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Check, Eye, EyeOff, Mic, Pencil, RotateCcw, Search, Trash2, Volume2, X } from 'lucide-react'
import { api, TTSVoiceProfile } from '../../lib/api'
import { Badge, Button, Input, Modal, Select } from '../ui/primitives'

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
  const [genderFilter, setGenderFilter] = useState<'all' | 'male' | 'female'>('all')
  const [accentFilter, setAccentFilter] = useState<'all' | 'Bắc' | 'Trung' | 'Nam'>('all')
  const [typeFilter, setTypeFilter] = useState<'all' | 'PRESET' | 'CLONED'>('all')
  const [showHidden, setShowHidden] = useState(false)
  const [editingVoiceId, setEditingVoiceId] = useState<string | null>(null)
  const [draftDesc, setDraftDesc] = useState('')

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
      if (typeFilter !== 'all' && v.voice_type !== typeFilter) return false
      if (genderFilter !== 'all' && (v.gender || '').toLowerCase() !== genderFilter) return false
      if (accentFilter !== 'all') {
        const acc = (v.accent || '').toLowerCase()
        if (!acc.includes(accentFilter.toLowerCase())) return false
      }
      if (q) {
        const hay = `${v.display_name} ${v.voice_id} ${v.accent || ''} ${v.description || ''}`.toLowerCase()
        if (!hay.includes(q)) return false
      }
      return true
    })
  }, [sourceVoices, search, genderFilter, accentFilter, typeFilter])

  const handleSaveDescription = async (voiceId: string) => {
    try {
      await api.updateDubbingVoiceMetadata(voiceId, { description: draftDesc })
      setEditingVoiceId(null)
      onRefreshVoices()
      if (showHidden) refetchWithHidden()
      onNotice?.(`Đã cập nhật mô tả cho giọng "${voiceId}" để AI nhận diện chính xác hơn.`)
    } catch (err: any) {
      onError?.(err?.message || 'Không thể cập nhật mô tả giọng.')
    }
  }

  return (
    <Modal
      open={open}
      onClose={onClose}
      title={`Thư viện Giọng đọc (${voices.length} giọng đang bật · ${providerId})`}
      maxWidth="max-w-5xl"
    >
      <div className="space-y-4 text-xs">
        {/* Filter & Action Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-2 flex-1 min-w-[260px]">
            <div className="relative flex-1 min-w-[180px] max-w-xs">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
              <Input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Tìm tên giọng, vùng, mô tả..."
                className="pl-8 h-8 text-xs"
              />
            </div>

            <Select
              className="h-8 w-32 text-xs"
              value={genderFilter}
              onChange={(e) => setGenderFilter(e.target.value as 'all' | 'male' | 'female')}
              aria-label="Lọc theo giới tính"
            >
              <option value="all">Mọi giới tính</option>
              <option value="male">Giọng Nam</option>
              <option value="female">Giọng Nữ</option>
            </Select>

            <Select
              className="h-8 w-32 text-xs"
              value={accentFilter}
              onChange={(e) => setAccentFilter(e.target.value as 'all' | 'Bắc' | 'Trung' | 'Nam')}
              aria-label="Lọc theo vùng miền"
            >
              <option value="all">Mọi vùng</option>
              <option value="Bắc">Miền Bắc</option>
              <option value="Trung">Miền Trung</option>
              <option value="Nam">Miền Nam</option>
            </Select>

            <Select
              className="h-8 w-36 text-xs"
              value={typeFilter}
              onChange={(e) => setTypeFilter(e.target.value as 'all' | 'PRESET' | 'CLONED')}
              aria-label="Lọc loại giọng"
            >
              <option value="all">Tất cả loại</option>
              <option value="PRESET">Giọng dựng sẵn</option>
              <option value="CLONED">Giọng clone</option>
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
              {showHidden ? 'Ẩn giọng đã xóa' : 'Xem giọng đã ẩn'}
            </Button>

            <Button
              size="sm"
              onClick={onOpenCloneModal}
              disabled={!supportsLocalCloning}
              title={
                supportsLocalCloning
                  ? 'Clone giọng mới từ file WAV/MP3'
                  : 'Chuyển sang VieNeu-TTS để clone giọng từ WAV cục bộ'
              }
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

        {/* Voice Grid */}
        {filteredVoices.length === 0 ? (
          <div className="rounded-xl border border-[#232734] bg-[#0B0C10] p-6 text-center text-slate-400">
            Không tìm thấy giọng nào khớp với bộ lọc hiện tại.
          </div>
        ) : (
          <div className="grid max-h-[58vh] grid-cols-1 gap-2.5 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-3">
            {filteredVoices.map((v) => {
              const isDefault = defaultVoiceId === v.voice_id
              const isHidden = Boolean(v.is_disabled)
              const isEditing = editingVoiceId === v.voice_id
              const genderLabel = v.gender === 'male' ? 'Nam' : v.gender === 'female' ? 'Nữ' : null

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
                        {v.voice_type === 'CLONED' && <Badge tone="accent">Clone</Badge>}
                        {isDefault && <Badge tone="success">Mặc định</Badge>}
                        {isHidden && <Badge tone="danger">Đã ẩn</Badge>}
                      </div>
                    </div>

                    {isEditing ? (
                      <div className="flex items-center gap-1 pt-0.5">
                        <Input
                          value={draftDesc}
                          onChange={(e) => setDraftDesc(e.target.value)}
                          placeholder="Mô tả chất giọng/phong cách cho AI..."
                          className="h-7 text-[11px]"
                        />
                        <Button size="sm" variant="primary" onClick={() => handleSaveDescription(v.voice_id)}>
                          <Check className="h-3 w-3" />
                        </Button>
                        <Button size="sm" variant="ghost" onClick={() => setEditingVoiceId(null)}>
                          <X className="h-3 w-3" />
                        </Button>
                      </div>
                    ) : (
                      <div className="text-[11px] text-slate-400">
                        {[genderLabel, v.accent, v.description].filter(Boolean).join(' · ') || v.provider_id}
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
                        <Volume2 className="h-3 w-3" /> Preview
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        title="Thêm/sửa mô tả giọng để AI chọn chính xác hơn"
                        onClick={() => {
                          setEditingVoiceId(v.voice_id)
                          setDraftDesc(v.description || '')
                        }}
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
                          onClick={async () => {
                            if (!window.confirm(`Xóa giọng clone "${v.display_name}"?`)) return
                            try {
                              await api.deleteDubbingVoice(v.voice_id)
                              onRefreshVoices()
                            } catch (err: any) {
                              onError?.(err?.message || 'Không thể xóa giọng clone.')
                            }
                          }}
                        >
                          <Trash2 className="h-3 w-3" />
                        </Button>
                      ) : isHidden ? (
                        <Button
                          size="sm"
                          variant="secondary"
                          title="Khôi phục giọng này vào Voice Library"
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
                            title="Ẩn/bỏ giọng này khỏi Voice Library & lựa chọn của AI"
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
