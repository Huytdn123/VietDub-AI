import React, { useEffect, useState } from 'react'
import {
  AlertTriangle,
  AudioWaveform,
  Check,
  ChevronDown,
  ChevronUp,
  GitMerge,
  Lock,
  Mic,
  Pencil,
  Play,
  Scissors,
  Square,
  Undo2,
  Volume2,
  X,
} from 'lucide-react'
import {
  api,
  AudioSpeakerProfile,
  DubbingSegment,
  SpeakerJob,
  SpeakerStatePayload,
  TTSVoiceProfile,
} from '../../lib/api'
import { formatTimecode } from '../../lib/utils'
import { Badge, Button, Input, Label, ProgressBar, Select } from '../ui/primitives'

interface SpeakerManagementPanelProps {
  projectId: string
  speakerState: SpeakerStatePayload | undefined
  voices: TTSVoiceProfile[]
  segments: DubbingSegment[]
  closeSignal?: number
  closeDrawerSignal?: number
  onExclusiveOpen?: (kind: 'sample' | 'review' | 'modal') => void
  onRefresh: () => void
  onPreviewTtsVoice: (voiceId: string, label?: string) => void
  onNotice: (msg: string) => void
  onError: (msg: string) => void
}

export const NARRATOR_VOICE_ID = 'Thiện Minh'

const UI_STATE_META: Record<string, { label: string; tone: 'neutral' | 'accent' | 'success' | 'warning' | 'danger' }> = {
  not_analyzed: { label: 'Chưa phân tích âm thanh', tone: 'neutral' },
  analyzing: { label: 'Đang phân tích giọng nói', tone: 'accent' },
  completed: { label: 'Hoàn thành', tone: 'success' },
  partial_ambiguous: { label: 'Một phần chưa xác định', tone: 'warning' },
  awaiting_review: { label: 'Chờ xác nhận', tone: 'warning' },
  model_error: { label: 'Lỗi model âm thanh', tone: 'danger' },
  worker_busy: { label: 'Worker đang bận', tone: 'warning' },
}

const PITCH_HINT: Record<string, string> = {
  low: 'Tông trầm',
  mid: 'Tông trung',
  medium: 'Tông trung',
  high: 'Tông cao',
  unknown: 'Chưa rõ tông',
}

export function SpeakerManagementPanel({
  projectId,
  speakerState,
  voices,
  segments,
  closeSignal,
  closeDrawerSignal,
  onExclusiveOpen,
  onRefresh,
  onPreviewTtsVoice,
  onNotice,
  onError,
}: SpeakerManagementPanelProps) {
  const [activeJob, setActiveJob] = useState<SpeakerJob | null>(null)
  const [playingSampleUrl, setPlayingSampleUrl] = useState<string | null>(null)
  const [playingSampleLabel, setPlayingSampleLabel] = useState<string>('')
  const [clipIdxByUuid, setClipIdxByUuid] = useState<Record<string, number>>({})
  const [editingUuid, setEditingUuid] = useState<string | null>(null)
  const [nameDraft, setNameDraft] = useState<string>('')
  const [reviewOpen, setReviewOpen] = useState(false)
  const [busyAction, setBusyAction] = useState(false)

  // Merge modal state
  const [mergeSrc, setMergeSrc] = useState<AudioSpeakerProfile | null>(null)
  const [mergeDstUuid, setMergeDstUuid] = useState<string>('')

  // Split modal state
  const [splitSrc, setSplitSrc] = useState<AudioSpeakerProfile | null>(null)
  const [splitSelectedIds, setSplitSelectedIds] = useState<string[]>([])
  const [splitNewName, setSplitNewName] = useState<string>('')
  const [splitNewVoice, setSplitNewVoice] = useState<string>('')

  useEffect(() => {
    setActiveJob(speakerState?.latest_job || null)
  }, [projectId, speakerState?.latest_job?.id, speakerState?.latest_job?.state])

  useEffect(() => {
    if (!closeSignal) return
    setPlayingSampleUrl(null)
    setEditingUuid(null)
  }, [closeSignal])

  useEffect(() => {
    if (!closeDrawerSignal) return
    setReviewOpen(false)
  }, [closeDrawerSignal])

  useEffect(() => {
    if (!mergeSrc && !splitSrc) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMergeSrc(null)
        setSplitSrc(null)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [mergeSrc, splitSrc])

  const activeJobId = activeJob?.id || null
  const isJobActiveState = Boolean(activeJob && ['PENDING', 'RUNNING'].includes(activeJob.state))

  useEffect(() => {
    if (!activeJobId || !isJobActiveState) return
    const es = new EventSource(`/api/speakers/jobs/${activeJobId}/events`)
    const onMsg = (ev: MessageEvent) => {
      try {
        const data = JSON.parse(ev.data)
        setActiveJob((prev) => ({ ...(prev || {}), ...data }))
        if (['COMPLETED', 'FAILED', 'CANCELLED'].includes(data.state)) {
          es.close()
          onRefresh()
        }
      } catch {
        // ignore keepalive
      }
    }
    es.addEventListener('speaker_snapshot', onMsg)
    es.addEventListener('speaker_progress', onMsg)
    es.onerror = () => {
      // Allow React Query polling fallback to keep progress synced when switching tabs
      es.close()
    }
    return () => es.close()
  }, [activeJobId, isJobActiveState, onRefresh])

  const speakers = speakerState?.speakers || []
  const counts = speakerState?.counts
  const isAnalyzing = Boolean(activeJob && ['PENDING', 'RUNNING'].includes(activeJob.state))
  const uiMeta = isAnalyzing
    ? UI_STATE_META.analyzing
    : UI_STATE_META[speakerState?.ui_state || 'not_analyzed'] || UI_STATE_META.not_analyzed
  const reviewQueue = speakerState?.review_queue || []

  const playOriginalClip = (startSec: number, endSec: number, label: string) => {
    onExclusiveOpen?.('sample')
    setEditingUuid(null)
    const url = `/api/projects/${projectId}/speakers/audio-sample?start_s=${startSec.toFixed(2)}&end_s=${endSec.toFixed(2)}`
    if (playingSampleUrl === url) {
      setPlayingSampleUrl(null)
      return
    }
    setPlayingSampleUrl(url)
    setPlayingSampleLabel(label)
  }

  const handleAnalyze = async () => {
    if (counts && counts.turns > 0) {
      if (
        !window.confirm(
          'Phân tích lại sẽ xóa sạch toàn bộ danh sách người nói, lịch sử chỉnh tay (đổi tên, đổi giọng, khóa giọng, gộp/tách) và phân tích mới hoàn toàn.\n\nBạn muốn tiếp tục?'
        )
      ) {
        return
      }
    }
    try {
      setBusyAction(true)
      const job = await api.analyzeProjectSpeakers(projectId, { auto_assign_voices: true, fresh_reset: true })
      setActiveJob(job)
      onNotice('Đang xóa kết quả cũ và phân tích lại người nói từ đầu...')
    } catch (err: any) {
      onError(err?.message || 'Không thể bắt đầu phân tích người nói.')
    } finally {
      setBusyAction(false)
    }
  }

  const handleCancelJob = async () => {
    if (!activeJob) return
    try {
      const res = await api.cancelSpeakerJob(activeJob.id)
      setActiveJob(res)
      onRefresh()
    } catch (err: any) {
      onError(err?.message || 'Không thể hủy tác vụ phân tích.')
    }
  }

  const handleRenameSave = async (sp: AudioSpeakerProfile) => {
    const trimmed = nameDraft.trim()
    if (!trimmed) return
    try {
      setBusyAction(true)
      await api.renameSpeaker(projectId, sp.speaker_uuid, trimmed)
      setEditingUuid(null)
      onRefresh()
      onNotice(`Đã đổi tên thành "${trimmed}".`)
    } catch (err: any) {
      onError(err?.message || 'Không thể đổi tên người nói.')
    } finally {
      setBusyAction(false)
    }
  }

  const handleUndo = async () => {
    try {
      setBusyAction(true)
      const res = await api.undoSpeakerCorrection(projectId)
      onRefresh()
      onNotice(`Đã hoàn tác: ${res.undone_operation?.summary || 'thao tác gần nhất'}.`)
    } catch (err: any) {
      onError(err?.message || 'Không có thao tác để hoàn tác.')
    } finally {
      setBusyAction(false)
    }
  }

  const handleConfirmMerge = async () => {
    if (!mergeSrc || !mergeDstUuid) return
    try {
      setBusyAction(true)
      await api.mergeSpeakers(projectId, mergeSrc.speaker_uuid, mergeDstUuid)
      setMergeSrc(null)
      setMergeDstUuid('')
      onRefresh()
      onNotice('Đã gộp người nói (giữ nguyên toàn bộ giọng ghi đè riêng của từng câu).')
    } catch (err: any) {
      onError(err?.message || 'Không thể gộp người nói.')
    } finally {
      setBusyAction(false)
    }
  }

  const handleConfirmSplit = async () => {
    if (!splitSrc || splitSelectedIds.length === 0) return
    try {
      setBusyAction(true)
      await api.splitSpeaker(projectId, {
        source_speaker_uuid: splitSrc.speaker_uuid,
        subtitle_segment_ids: splitSelectedIds,
        new_display_name: splitNewName.trim() || undefined,
        new_voice_id: splitNewVoice || undefined,
      })
      setSplitSrc(null)
      setSplitSelectedIds([])
      setSplitNewName('')
      setSplitNewVoice('')
      onRefresh()
      onNotice('Đã tách các câu đã chọn sang người nói mới.')
    } catch (err: any) {
      onError(err?.message || 'Không thể tách người nói.')
    } finally {
      setBusyAction(false)
    }
  }

  const splitCandidateSegs = splitSrc
    ? segments.filter((s) => s.speaker_uuid === splitSrc.speaker_uuid)
    : []

  return (
    <div className="space-y-3 rounded-xl border border-[#232734] bg-[#0B0C10] p-4 text-xs">
      {/* Header & Controls */}
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <AudioWaveform className="h-4 w-4 text-[#7BA0FF]" />
          <span className="text-sm font-medium text-white">Quản lý Người nói (Chỉ âm thanh)</span>
          <Badge tone={uiMeta.tone}>{uiMeta.label}</Badge>
          {counts && counts.speakers > 0 && (
            <span className="text-slate-400">
              {counts.speakers} người · {counts.segments_assigned}/{counts.segments_total} câu đã gán
              {counts.segments_ambiguous > 0 ? ` · ${counts.segments_ambiguous} chưa rõ` : ''}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0 ml-auto">
          {speakerState?.can_undo && (
            <Button size="sm" variant="outline" disabled={busyAction} onClick={handleUndo}>
              <Undo2 className="h-3.5 w-3.5" /> Hoàn tác
            </Button>
          )}
          {reviewQueue.length > 0 && (
            <Button
              size="sm"
              variant={reviewOpen ? 'primary' : 'secondary'}
              onClick={() => {
                const next = !reviewOpen
                setReviewOpen(next)
                if (next) {
                  setEditingUuid(null)
                  setPlayingSampleUrl(null)
                  onExclusiveOpen?.('review')
                }
              }}
            >
              <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
              Cần xem lại ({reviewQueue.length})
              {reviewOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </Button>
          )}
          {isAnalyzing ? (
            <Button size="sm" variant="danger" onClick={handleCancelJob}>
              <Square className="h-3.5 w-3.5" /> Hủy phân tích
            </Button>
          ) : (
            <Button
              size="sm"
              disabled={busyAction || !speakerState?.models?.ready || !speakerState?.audio_source_available}
              onClick={handleAnalyze}
            >
              <Mic className="h-3.5 w-3.5" />
              {counts && counts.turns > 0 ? 'Phân tích lại người nói' : 'Phân tích người nói'}
            </Button>
          )}
        </div>
      </div>

      {/* Review Queue Drawer (shown directly below header buttons; mutually exclusive with History) */}
      {reviewOpen && reviewQueue.length > 0 && (
        <div className="rounded-xl border border-amber-500/35 bg-amber-500/5 p-3 space-y-2 max-h-72 overflow-y-auto">
          <div className="font-medium text-amber-200 flex items-center gap-1.5">
            <AlertTriangle className="h-3.5 w-3.5" />
            Danh sách câu cần xác nhận người nói ({reviewQueue.length})
          </div>
          {reviewQueue.map((item) => (
            <div key={item.subtitle_segment_id} className="rounded-lg border border-[#232734] bg-[#0E1016] p-2.5 space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[#7BA0FF]">#{item.segment_index}</span>
                  <span className="font-mono text-slate-400">
                    {formatTimecode(item.start_ms / 1000)} → {formatTimecode(item.end_ms / 1000)}
                  </span>
                  <Badge tone={item.status === 'ambiguous' ? 'warning' : 'neutral'}>
                    {item.status === 'ambiguous' ? 'Chưa xác định' : 'Độ tin cậy thấp'}
                  </Badge>
                  {item.diarization_confidence != null && (
                    <span className="text-slate-400">{Math.round(item.diarization_confidence * 100)}%</span>
                  )}
                </div>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() =>
                    playOriginalClip(
                      item.start_ms / 1000,
                      Math.max(item.start_ms / 1000 + 0.6, item.end_ms / 1000),
                      `Câu #${item.segment_index}`
                    )
                  }
                >
                  <Play className="h-3 w-3" /> Nghe gốc
                </Button>
              </div>
              <div className="text-slate-200">{item.translated_text || item.original_text}</div>
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <Select
                  className="h-7 flex-1 min-w-[180px] text-xs"
                  value={item.suggested_speaker_uuid || speakers.find((s) => s.speaker_key === 'SPEAKER_00')?.speaker_uuid || ''}
                  onChange={async (e) => {
                    try {
                      await api.assignSegmentSpeaker(projectId, item.subtitle_segment_id, e.target.value || null)
                      onRefresh()
                    } catch (err: any) {
                      onError(err?.message || 'Không thể gán người nói.')
                    }
                  }}
                >
                  {speakers.map((sp) => (
                    <option key={sp.speaker_uuid} value={sp.speaker_uuid}>
                      {sp.display_name} ({sp.speaker_key})
                    </option>
                  ))}
                </Select>
                <Button
                  size="sm"
                  variant="outline"
                  className="shrink-0"
                  onClick={async () => {
                    const sp00 = speakers.find((s) => s.speaker_key === 'SPEAKER_00')
                    if (!sp00) return
                    await api.assignSegmentSpeaker(projectId, item.subtitle_segment_id, sp00.speaker_uuid)
                    onRefresh()
                  }}
                >
                  Chuyển về SP00
                </Button>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Model Error + Self-Recovery Download */}
      {speakerState && !speakerState.models.ready && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-rose-200">
          <span>
            Model phân tách người nói chưa sẵn sàng:{' '}
            {speakerState.models.missing_models.join(', ') || speakerState.models.dependency_error}
          </span>
          {speakerState.models.missing_models.length > 0 && speakerState.models.dependencies_ok && (
            <Button
              size="sm"
              variant="secondary"
              disabled={busyAction}
              onClick={async () => {
                try {
                  setBusyAction(true)
                  const res = await api.downloadSpeakerModels(false)
                  onRefresh()
                  onNotice(
                    res.downloaded.length > 0
                      ? `Đã tải xong model âm thanh: ${res.downloaded.join(', ')}`
                      : 'Model âm thanh đã đầy đủ và hợp lệ.'
                  )
                } catch (err: any) {
                  onError(err?.message || 'Không thể tải model âm thanh.')
                } finally {
                  setBusyAction(false)
                }
              }}
            >
              {busyAction ? 'Đang tải...' : 'Tải model âm thanh (~28 MB)'}
            </Button>
          )}
        </div>
      )}

      {/* Real Progress Bar */}
      {isAnalyzing && activeJob && (
        <div className="space-y-1.5 rounded-lg border border-[#315EFB]/35 bg-[#0E1016] p-3">
          <div className="flex items-center justify-between">
            <span className="text-slate-200">{activeJob.current_step_message}</span>
            <span className="font-mono text-[#7BA0FF] tabular-nums">{activeJob.progress_percent.toFixed(0)}%</span>
          </div>
          <ProgressBar value={activeJob.progress_percent} />
        </div>
      )}

      {activeJob?.state === 'FAILED' && activeJob.error_message && (
        <div className="rounded-lg border border-rose-500/35 bg-rose-500/10 p-2.5 text-rose-200">
          {activeJob.error_message}
        </div>
      )}

      {/* Original Audio Sample Player (zero duplicate files — streamed directly from original audio) */}
      {playingSampleUrl && (
        <div className="flex flex-wrap items-center gap-3 rounded-lg border border-[#315EFB]/35 bg-[#315EFB]/10 p-2.5">
          <Volume2 className="h-4 w-4 text-[#7BA0FF] shrink-0" />
          <span className="font-medium text-[#BFD0FF]">Mẫu giọng gốc: {playingSampleLabel}</span>
          <audio
            autoPlay
            controls
            src={playingSampleUrl}
            onPlay={(e) => {
              const cur = e.currentTarget
              document.querySelectorAll('audio').forEach((a) => {
                if (a !== cur && !a.paused) a.pause()
              })
            }}
            className="h-8 flex-1 min-w-[220px]"
          />
          <button
            type="button"
            className="text-slate-400 hover:text-white cursor-pointer"
            onClick={() => setPlayingSampleUrl(null)}
            aria-label="Đóng trình phát mẫu"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {/* Speaker Cards (NO face images — audio waveform icons only) */}
      {speakers.length === 0 ? (
        <div className="rounded-lg border border-dashed border-[#2A3042] p-4 text-center text-slate-400">
          Chưa phát hiện người nói. Bấm <strong className="text-slate-200">&ldquo;Phân tích người nói&rdquo;</strong> để tự động tách theo giọng gốc (hoạt động với cả người thật, hoạt hình/Donghua và thuyết minh ngoài khung hình).
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {speakers.map((sp) => {
            const isNarrator = sp.speaker_key === 'SPEAKER_00'
            const assignedSegs = segments.filter((g) => g.speaker_uuid === sp.speaker_uuid)
            const clips =
              sp.sample_clips && sp.sample_clips.length > 0
                ? sp.sample_clips
                : assignedSegs.slice(0, 6).map((g) => ({
                    turn_id: `seg-${g.id}`,
                    start_time: g.start_ms / 1000,
                    end_time: Math.max(g.start_ms / 1000 + 0.5, g.end_ms / 1000),
                    duration_seconds: Math.max(0.1, (g.end_ms - g.start_ms) / 1000),
                    confidence: g.diarization_confidence ?? 0,
                    is_anchor: false,
                  }))
            const displaySpeechSeconds =
              sp.total_speech_seconds > 0
                ? sp.total_speech_seconds
                : assignedSegs.reduce((sum, g) => sum + Math.max(0, (g.end_ms - g.start_ms) / 1000), 0)
            const clipIdx = Math.min(clipIdxByUuid[sp.speaker_uuid] ?? 0, Math.max(0, clips.length - 1))
            const activeClip = clips[clipIdx]
            const isEditing = editingUuid === sp.speaker_uuid
            const voiceOptions = isNarrator
              ? voices.filter((v) => v.voice_id === NARRATOR_VOICE_ID)
              : voices.filter((v) => {
                  if (v.voice_id === NARRATOR_VOICE_ID) return false
                  if (v.voice_id === sp.voice_id) return true
                  return !speakers.some((other) => other.speaker_uuid !== sp.speaker_uuid && other.voice_id === v.voice_id)
                })

            return (
              <div
                key={sp.speaker_uuid}
                className="min-w-0 rounded-xl border border-[#232734] bg-[#0E1016] p-3.5 space-y-2.5 transition-colors hover:border-[#315EFB]/45"
              >
                {/* Row 1: Waveform Icon + Name + Badges */}
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#315EFB]/15 text-[#7BA0FF]">
                      <AudioWaveform className="h-4 w-4" />
                    </div>
                    <div className="min-w-0">
                      {isEditing ? (
                        <div className="flex items-center gap-1.5">
                          <Input
                            className="h-7 text-xs w-40"
                            value={nameDraft}
                            onChange={(e) => setNameDraft(e.target.value)}
                            onKeyDown={(e) => e.key === 'Enter' && handleRenameSave(sp)}
                            autoFocus
                          />
                          <Button size="sm" onClick={() => handleRenameSave(sp)} disabled={busyAction}>
                            <Check className="h-3 w-3" />
                          </Button>
                          <Button size="sm" variant="outline" onClick={() => setEditingUuid(null)}>
                            <X className="h-3 w-3" />
                          </Button>
                        </div>
                      ) : (
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <span className="font-semibold text-white truncate">{sp.display_name}</span>
                          {sp.display_name !== sp.speaker_key && (
                            <span className="font-mono text-[10px] text-slate-400">{sp.speaker_key}</span>
                          )}
                          <button
                            type="button"
                            className="text-slate-400 hover:text-white cursor-pointer"
                            title="Đổi tên người nói"
                            onClick={() => {
                              setPlayingSampleUrl(null)
                              setMergeSrc(null)
                              setSplitSrc(null)
                              setEditingUuid(sp.speaker_uuid)
                              setNameDraft(sp.display_name)
                            }}
                          >
                            <Pencil className="h-3 w-3" />
                          </button>
                        </div>
                      )}
                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400 mt-0.5 tabular-nums">
                        <span>{sp.segment_count} câu</span>
                        <span>· {displaySpeechSeconds.toFixed(1)}s</span>
                        {sp.pitch_band && sp.pitch_band !== 'unknown' && (
                          <span>· {PITCH_HINT[sp.pitch_band] || sp.pitch_band}</span>
                        )}
                        {sp.confidence != null && <span>· {Math.round(sp.confidence * 100)}% tin cậy</span>}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {isNarrator && <Badge tone="accent">Mặc định</Badge>}
                    <Badge tone={sp.status === 'manual' ? 'accent' : sp.status === 'auto_accepted' ? 'success' : 'warning'}>
                      {sp.status === 'manual' ? 'Đã chỉnh' : sp.status === 'auto_accepted' ? 'Tự động' : 'Cần xem'}
                    </Badge>
                  </div>
                </div>

                {/* Row 2: Voice Assignment (SPEAKER_00 fixed; others hide narrator & used voices) */}
                <div className="flex items-center gap-2 min-w-0">
                  {isNarrator ? (
                    <div
                      className="flex h-8 flex-1 min-w-0 items-center gap-1.5 rounded-lg border border-[#315EFB]/35 bg-[#315EFB]/10 px-2.5 text-xs text-[#BFD0FF]"
                      title={`Giọng người kể chuyện cố định '${NARRATOR_VOICE_ID}', không thể thay đổi`}
                    >
                      <Lock className="h-3 w-3 shrink-0" />
                      <span className="truncate font-medium">{sp.voice_id || NARRATOR_VOICE_ID} (Cố định)</span>
                    </div>
                  ) : (
                    <Select
                      className="h-8 flex-1 min-w-0 text-xs"
                      value={sp.voice_id}
                      onChange={async (e) => {
                        const nextVoice = e.target.value
                        if (!nextVoice || nextVoice === sp.voice_id) return
                        try {
                          await api.updateSpeakerVoice(projectId, sp.speaker_uuid, { voice_id: nextVoice })
                          onRefresh()
                          onNotice(`Đã đổi giọng "${sp.display_name}" → ${nextVoice}.`)
                        } catch (err: any) {
                          onError(err?.message || 'Không thể đổi giọng.')
                        }
                      }}
                    >
                      {voiceOptions.map((v) => (
                        <option key={v.voice_id} value={v.voice_id}>
                          {v.voice_type === 'CLONED' ? '[Clone] ' : ''}
                          {v.display_name}
                        </option>
                      ))}
                    </Select>
                  )}
                  <Button
                    size="sm"
                    variant="outline"
                    title="Nghe mẫu giọng Việt đang gán"
                    onClick={() => onPreviewTtsVoice(sp.voice_id, `${sp.display_name} → ${sp.voice_id}`)}
                  >
                    <Volume2 className="h-3.5 w-3.5 text-[#7BA0FF]" /> Giọng Việt
                  </Button>
                </div>

                {/* Row 3: Original Sample Preview + Merge / Split */}
                <div className="flex items-center justify-between gap-2 pt-0.5">
                  <div className="flex items-center gap-1.5 min-w-0">
                    {clips.length > 0 && activeClip && (
                      <>
                        <Button
                          size="sm"
                          variant="secondary"
                          className="shrink-0"
                          onClick={() =>
                            playOriginalClip(
                              activeClip.start_time,
                              activeClip.end_time,
                              `${sp.display_name} (${formatTimecode(activeClip.start_time)})`
                            )
                          }
                        >
                          <Play className="h-3 w-3" /> Mẫu gốc ({activeClip.duration_seconds.toFixed(1)}s)
                        </Button>
                        {(() => {
                          const formatClipLabel = (
                            c: { start_time: number; end_time: number },
                            fallbackIdx: number
                          ): { label: string; title: string } => {
                            const overlapping = segments
                              .filter((g) => {
                                const gs = g.start_ms / 1000
                                const ge = g.end_ms / 1000
                                return Math.min(c.end_time, ge) - Math.max(c.start_time, gs) > 0.05
                              })
                              .sort((a, b) => a.segment_index - b.segment_index)
                            const sameSpk = overlapping.filter((g) => g.speaker_uuid === sp.speaker_uuid)
                            const picked = sameSpk.length > 0 ? sameSpk : overlapping
                            if (picked.length > 0) {
                              const first = picked[0]
                              const last = picked[picked.length - 1]
                              const num =
                                first.segment_index === last.segment_index
                                  ? `#${first.segment_index}`
                                  : `#${first.segment_index}–#${last.segment_index}`
                              const ts = formatTimecode(first.start_ms / 1000).slice(0, 8)
                              return {
                                label: `${num} (${ts})`,
                                title: picked.map((g) => `#${g.segment_index}: ${g.translated_text || ''}`).join(' | '),
                              }
                            }
                            return {
                              label: `#${fallbackIdx + 1} (${formatTimecode(c.start_time).slice(0, 8)})`,
                              title: '',
                            }
                          }
                          if (clips.length > 1) {
                            return (
                              <Select
                                className="h-7 w-36 text-[11px] shrink-0 font-mono"
                                value={String(clipIdx)}
                                onChange={(e) =>
                                  setClipIdxByUuid((prev) => ({ ...prev, [sp.speaker_uuid]: Number(e.target.value) }))
                                }
                                aria-label="Chọn câu mẫu khác"
                              >
                                {clips.map((c, idx) => (
                                  <option key={c.turn_id} value={String(idx)}>
                                    {formatClipLabel(c, idx).label}
                                  </option>
                                ))}
                              </Select>
                            )
                          }
                          const info = formatClipLabel(activeClip, 0)
                          return (
                            <span
                              className="inline-flex items-center h-7 px-2.5 rounded-lg bg-[#141C2B] border border-[#2A3347] text-[11px] font-mono text-[#AEB8CC] shrink-0"
                              title={info.title}
                            >
                              {info.label}
                            </span>
                          )
                        })()}
                      </>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5 shrink-0 ml-auto">
                    {!isNarrator && speakers.length > 1 && (
                      <Button
                        size="sm"
                        variant="outline"
                        title="Gộp người nói này vào người nói khác"
                        onClick={() => {
                          onExclusiveOpen?.('modal')
                          setPlayingSampleUrl(null)
                          setEditingUuid(null)
                          setSplitSrc(null)
                          setMergeSrc(sp)
                          const firstOther = speakers.find((x) => x.speaker_uuid !== sp.speaker_uuid)
                          setMergeDstUuid(firstOther?.speaker_uuid || '')
                        }}
                      >
                        <GitMerge className="h-3 w-3" /> Gộp
                      </Button>
                    )}
                    {sp.segment_count > 1 && (
                      <Button
                        size="sm"
                        variant="outline"
                        title="Tách một số câu sang người nói mới"
                        onClick={() => {
                          onExclusiveOpen?.('modal')
                          setPlayingSampleUrl(null)
                          setEditingUuid(null)
                          setMergeSrc(null)
                          setSplitSrc(sp)
                          setSplitSelectedIds([])
                          setSplitNewName('')
                          const usedSet = new Set(speakers.map((x) => x.voice_id))
                          usedSet.add(NARRATOR_VOICE_ID)
                          const firstUnused = voices.find((v) => !usedSet.has(v.voice_id))
                          setSplitNewVoice(firstUnused?.voice_id || '')
                        }}
                      >
                        <Scissors className="h-3 w-3" /> Tách
                      </Button>
                    )}
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      )}

      {/* Merge Modal */}
      {mergeSrc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-md rounded-xl border border-[#2A3042] bg-[#11141D] p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Gộp người nói</h3>
              <button type="button" onClick={() => setMergeSrc(null)} className="text-slate-400 hover:text-white cursor-pointer">
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-xs text-slate-300">
              Gộp <strong className="text-white">{mergeSrc.display_name}</strong> ({mergeSrc.segment_count} câu, {mergeSrc.total_speech_seconds.toFixed(1)}s) vào người nói đích. Tên và giọng sẽ lấy theo người nói đích (giọng ghi đè riêng của từng câu vẫn giữ nguyên).
            </p>
            <div>
              <Label>Chọn người nói đích</Label>
              <Select value={mergeDstUuid} onChange={(e) => setMergeDstUuid(e.target.value)}>
                {speakers
                  .filter((x) => x.speaker_uuid !== mergeSrc.speaker_uuid)
                  .map((x) => (
                    <option key={x.speaker_uuid} value={x.speaker_uuid}>
                      {x.display_name} ({x.segment_count} câu · {x.total_speech_seconds.toFixed(1)}s · {x.voice_id})
                    </option>
                  ))}
              </Select>
            </div>
            <div className="flex justify-end gap-2">
              <Button size="sm" variant="outline" onClick={() => setMergeSrc(null)}>Hủy</Button>
              <Button size="sm" disabled={!mergeDstUuid || busyAction} onClick={handleConfirmMerge}>
                <GitMerge className="h-3.5 w-3.5" /> Xác nhận gộp
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* Split Modal */}
      {splitSrc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-lg rounded-xl border border-[#2A3042] bg-[#11141D] p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Tách người nói từ {splitSrc.display_name}</h3>
              <button type="button" onClick={() => setSplitSrc(null)} className="text-slate-400 hover:text-white cursor-pointer">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <Label>Tên người nói mới</Label>
                <Input value={splitNewName} onChange={(e) => setSplitNewName(e.target.value)} placeholder="VD: Người dẫn chuyện" />
              </div>
              <div>
                <Label>Giọng Việt ban đầu (chỉ hiện giọng chưa dùng)</Label>
                <Select value={splitNewVoice} onChange={(e) => setSplitNewVoice(e.target.value)}>
                  {voices
                    .filter((v) => v.voice_id !== NARRATOR_VOICE_ID && !speakers.some((x) => x.voice_id === v.voice_id))
                    .map((v) => (
                      <option key={v.voice_id} value={v.voice_id}>
                        {v.voice_type === 'CLONED' ? '[Clone] ' : ''}
                        {v.display_name}
                      </option>
                    ))}
                </Select>
              </div>
            </div>
            <div className="max-h-56 overflow-y-auto space-y-1.5 rounded-lg border border-[#232734] bg-[#0B0C10] p-2.5">
              {splitCandidateSegs.map((s) => {
                const checked = splitSelectedIds.includes(s.subtitle_segment_id)
                return (
                  <label key={s.id} className="flex items-start gap-2 rounded p-1.5 hover:bg-white/5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() =>
                        setSplitSelectedIds((prev) =>
                          checked ? prev.filter((x) => x !== s.subtitle_segment_id) : [...prev, s.subtitle_segment_id]
                        )
                      }
                      className="mt-0.5 accent-[#315EFB]"
                    />
                    <span className="text-xs text-slate-200">
                      <span className="font-mono text-[#7BA0FF]">#{s.segment_index}</span> {s.translated_text || s.source_text}
                    </span>
                  </label>
                )
              })}
            </div>
            <div className="flex justify-end gap-2">
              <Button size="sm" variant="outline" onClick={() => setSplitSrc(null)}>Hủy</Button>
              <Button size="sm" disabled={splitSelectedIds.length === 0 || busyAction} onClick={handleConfirmSplit}>
                <Scissors className="h-3.5 w-3.5" /> Tách ({splitSelectedIds.length} câu)
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
