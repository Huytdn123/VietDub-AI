import React, { useEffect, useMemo, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  ArrowLeft,
  AudioLines,
  AudioWaveform,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  Film,
  Library,
  Mic,
  Pause,
  Pencil,
  Play,
  RefreshCw,
  RotateCcw,
  Sliders,
  Sparkles,
  Square,
  Volume2,
} from 'lucide-react'
import {
  api,
  DubbingJob,
  DubbingProjectState,
  DubbingSegment,
  ProjectSummary,
  TTSVoiceProfile,
} from '../lib/api'
import { formatTimecode } from '../lib/utils'
import { LocalTtsManagerCard } from '../components/dubbing/LocalTtsManagerCard'
import { VoiceCloneModal } from '../components/dubbing/VoiceCloneModal'
import { VoiceLibraryModal } from '../components/dubbing/VoiceLibraryModal'
import { Badge, Button, Card, CardContent, CardHeader, CardTitle, Input, Label, ProgressBar, Select, Switch } from '../components/ui/primitives'

const SEG_BADGE_TONE: Record<string, 'neutral' | 'accent' | 'success' | 'warning' | 'danger'> = {
  SYNCED: 'success',
  COMPLETED: 'success',
  CACHED: 'accent',
  PROCESSING: 'warning',
  PENDING: 'neutral',
  FAILED: 'danger',
  SKIPPED: 'neutral',
}

const SEG_STATUS_LABEL: Record<string, string> = {
  SYNCED: 'Đã xong',
  COMPLETED: 'Đã xong',
  CACHED: 'Sẵn trong cache',
  PROCESSING: 'Đang đọc...',
  PENDING: 'Chờ tạo',
  FAILED: 'Bị lỗi',
  SKIPPED: 'Đã bỏ qua',
}

const JOB_STATE_LABEL: Record<string, string> = {
  PENDING: 'Đang chờ',
  RUNNING: 'Đang chạy',
  PROCESSING: 'Đang chạy',
  PAUSED: 'Đang tạm dừng',
  COMPLETED: 'Hoàn tất',
  FAILED: 'Thất bại',
  CANCELLED: 'Đã hủy',
}

const WORKER_STATE_LABEL: Record<string, string> = {
  READY: 'Sẵn sàng',
  BUSY: 'Đang chạy',
  LOADING_MODEL: 'Đang tải model',
  STARTING: 'Đang khởi động',
  PAUSED: 'Đang tạm dừng',
  STOPPED: 'Đang tắt',
  ERROR: 'Lỗi',
}

const EMOTION_OPTIONS = [
  { id: 'neutral', label: 'Tự nhiên' },
  { id: 'cheerful', label: 'Hào hứng / Vui' },
  { id: 'surprised', label: 'Ngạc nhiên' },
  { id: 'tense', label: 'Gấp gáp / Căng thẳng' },
  { id: 'angry', label: 'Mạnh mẽ / Giận dữ' },
  { id: 'sad', label: 'Trầm buồn' },
  { id: 'whisper', label: 'Thì thầm / Nhẹ nhàng' },
  { id: 'calm', label: 'Êm dịu / Kể chuyện' },
]

export function DubbingPage() {
  const { projectId: routeProjectId } = useParams()
  const navigate = useNavigate()
  const qc = useQueryClient()

  const { data: projects = [] } = useQuery({
    queryKey: ['projects'],
    queryFn: api.listProjects,
  })
  const activeProjectId = routeProjectId || projects[0]?.id || ''
  const activeProject: ProjectSummary | undefined = projects.find((p) => p.id === activeProjectId)

  const { data: enginesData, refetch: refetchEngines } = useQuery({
    queryKey: ['dubbing-engines'],
    queryFn: api.getDubbingEngines,
  })
  const { data: enginesStatusData, refetch: refetchEnginesStatus } = useQuery({
    queryKey: ['dubbing-engines-status'],
    queryFn: () => api.getDubbingEnginesStatus(false),
    refetchInterval: 30_000,
  })
  const { data: workerWrap, refetch: refetchWorker } = useQuery({
    queryKey: ['dubbing-worker-status'],
    queryFn: api.getDubbingWorkerStatus,
    refetchInterval: (q) => {
      const st = q.state.data?.worker?.state
      const busy = q.state.data?.dubbing_job_active || st === 'BUSY' || st === 'LOADING_MODEL' || st === 'STARTING'
      return busy ? 3_000 : 10_000
    },
  })

  const { data: dubState, isLoading: dubLoading, refetch: refetchDubState } = useQuery<DubbingProjectState>({
    queryKey: ['dubbing-project', activeProjectId],
    queryFn: () => api.getProjectDubbing(activeProjectId),
    enabled: Boolean(activeProjectId),
  })

  const dp = dubState?.dubbing_project
  const activeProvider = dp?.provider || enginesData?.default_engine || 'vieneu'
  const activePrecision = dp?.model_id?.includes('fp32') ? 'fp32' : 'int8'
  const activeEngineMeta = useMemo(
    () => (enginesData?.engines || []).find((e: any) => e.engine_id === activeProvider),
    [enginesData, activeProvider]
  )

  const { data: voicesRes, refetch: refetchVoices } = useQuery({
    queryKey: ['dubbing-voices', activeProvider, activeProjectId],
    queryFn: () => api.listDubbingVoices({ provider_id: activeProvider, project_id: activeProjectId }),
    enabled: Boolean(activeProjectId),
  })

  const [activeJob, setActiveJob] = useState<DubbingJob | null>(null)
  const [cloneModalOpen, setCloneModalOpen] = useState(false)
  const [voiceLibraryOpen, setVoiceLibraryOpen] = useState(false)
  const [systemPanelOpen, setSystemPanelOpen] = useState(false)
  const [voiceAdvancedOpen, setVoiceAdvancedOpen] = useState(false)
  const [audioAdvancedOpen, setAudioAdvancedOpen] = useState(false)
  const [sentencesOpen, setSentencesOpen] = useState(true)
  const [editingSegId, setEditingSegId] = useState<string | null>(null)
  const [segSpokenDrafts, setSegSpokenDrafts] = useState<Record<string, string>>({})
  const [previewAudioUrl, setPreviewAudioUrl] = useState<string | null>(null)
  const [previewLabel, setPreviewLabel] = useState<string>('')
  const [statusNotice, setStatusNotice] = useState<string | null>(null)
  const [errorNotice, setErrorNotice] = useState<string | null>(null)
  const [exportFormat, setExportFormat] = useState<'mp4' | 'wav' | 'm4a' | 'mp3'>('mp4')
  const [keepOriginalTrack, setKeepOriginalTrack] = useState(false)
  const [includeSubtitles, setIncludeSubtitles] = useState<'none' | 'soft' | 'burn_in'>('none')
  const [subtitleContentMode, setSubtitleContentMode] = useState<'vietnamese' | 'bilingual' | 'original'>('vietnamese')
  const [exportResult, setExportResult] = useState<any>(null)
  const [playingSegId, setPlayingSegId] = useState<string | null>(null)

  useEffect(() => {
    setActiveJob(dubState?.latest_job || null)
  }, [activeProjectId, dubState?.latest_job?.id, dubState?.latest_job?.state])

  useEffect(() => {
    setExportResult(null)
    setStatusNotice(null)
    setErrorNotice(null)
    setEditingSegId(null)
    setPlayingSegId(null)
  }, [activeProjectId])

  useEffect(() => {
    if (!activeJob?.id) return
    if (['COMPLETED', 'FAILED', 'CANCELLED'].includes(activeJob.state)) return

    const es = new EventSource(`/api/dubbing/jobs/${activeJob.id}/events`)
    const onMsg = (ev: MessageEvent) => {
      try {
        const data = JSON.parse(ev.data)
        setActiveJob((prev) => ({ ...(prev || {}), ...data }))
        refetchDubState()
        if (['COMPLETED', 'FAILED', 'CANCELLED'].includes(data.state)) {
          es.close()
        }
      } catch {
        // ignore keepalive frames
      }
    }
    es.addEventListener('dubbing_snapshot', onMsg)
    es.addEventListener('dubbing_progress', onMsg)
    return () => es.close()
  }, [activeJob?.id, activeJob?.state, refetchDubState])

  const refreshAll = () => {
    refetchEngines()
    void qc
      .fetchQuery({
        queryKey: ['dubbing-engines-status'],
        queryFn: () => api.getDubbingEnginesStatus(true),
        staleTime: 0,
      })
      .catch(() => refetchEnginesStatus())
    refetchWorker()
    refetchDubState()
    refetchVoices()
  }

  const updateSettingsMut = useMutation({
    mutationFn: (body: Record<string, unknown>) => api.updateProjectDubbingSettings(activeProjectId, body),
    onSuccess: (next) => {
      qc.setQueryData(['dubbing-project', activeProjectId], next)
      setErrorNotice(null)
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Không thể cập nhật cấu hình lồng tiếng.'),
  })

  const previewVoiceMut = useMutation({
    mutationFn: (v: { provider_id: string; voice_id: string; label?: string }) =>
      api.previewDubbingVoice({
        provider_id: 'vieneu',
        voice_id: v.voice_id,
        project_id: activeProjectId,
        precision: activePrecision,
      }),
    onSuccess: (res, vars) => {
      setErrorNotice(null)
      if (res?.preview_url) {
        setPreviewAudioUrl(`${res.preview_url}?t=${Date.now()}`)
        setPreviewLabel(`${vars.label || vars.voice_id}`)
      }
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Không tạo được audio nghe thử.'),
  })

  const generateMut = useMutation({
    mutationFn: (opts?: { segment_ids?: string[]; speaker_key?: string; force_regenerate?: boolean }) =>
      api.generateProjectDubbing(activeProjectId, opts),
    onSuccess: (job) => {
      setErrorNotice(null)
      setActiveJob(job)
      setStatusNotice('Đang bắt đầu tách giọng gốc, phân tích cảm xúc và lồng tiếng trên máy...')
      refetchDubState()
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Không thể khởi chạy tác vụ lồng tiếng.'),
  })

  const mixMut = useMutation({
    mutationFn: () => api.mixProjectDubbing(activeProjectId),
    onSuccess: (job) => {
      setErrorNotice(null)
      setActiveJob(job)
      setStatusNotice('Đang hòa âm lại giọng lồng tiếng với nhạc nền & hiệu ứng...')
      refetchDubState()
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Lỗi hòa âm audio.'),
  })

  const exportMut = useMutation({
    mutationFn: () =>
      api.exportProjectDubbing(activeProjectId, {
        format: exportFormat,
        keep_original_audio_track: keepOriginalTrack,
        include_subtitles: exportFormat === 'mp4' ? includeSubtitles : 'none',
        subtitle_content_mode: subtitleContentMode,
      }),
    onSuccess: (res) => {
      setErrorNotice(null)
      setExportResult(res)
      setStatusNotice(`Đã xuất thành công file ${res.filename}!`)
    },
    onError: (err: any) => setErrorNotice(err?.message || 'Lỗi xuất file lồng tiếng.'),
  })

  const voices: TTSVoiceProfile[] = voicesRes?.voices || []
  const counts = dubState?.counts || { total: 0, pending: 0, processing: 0, completed: 0, failed: 0, cached: 0, skipped: 0 }
  const mixSettings = dp?.mix_settings || {}
  const expressiveOn = mixSettings.expressive_mode !== false
  const audioTracks = activeProject?.media?.audio_tracks || []
  const workerState = workerWrap?.worker?.state || 'READY'
  const isJobRunning = Boolean(activeJob && ['PENDING', 'RUNNING', 'PROCESSING', 'PAUSED'].includes(activeJob.state))
  const effectiveSystemLabel =
    workerState === 'ERROR' || workerState === 'STOPPED' || workerState === 'LOADING_MODEL'
      ? WORKER_STATE_LABEL[workerState] || workerState
      : isJobRunning
      ? activeJob?.state === 'PAUSED'
        ? 'Đang tạm dừng'
        : 'Đang chạy'
      : WORKER_STATE_LABEL[workerState] || workerState
  const hasDubbedAudio = counts.completed > 0 || (dubState?.segments || []).some((s) => s.has_audio)
  const showGenerateJobBanner = Boolean(
    activeJob &&
      activeJob.job_type !== 'sync' &&
      !(activeJob.state === 'COMPLETED' && !hasDubbedAudio)
  )
  const showMixJobBanner = Boolean(activeJob && activeJob.job_type === 'sync' && hasDubbedAudio)
  const bgBedLevel = Math.round(((Number(mixSettings.bg_volume ?? 0.8) + Number(mixSettings.sfx_volume ?? 0.8)) / 2) * 100)

  const handleClearProjectCache = async () => {
    if (!activeProjectId) return
    if (!window.confirm('Xóa cache audio đã tạo của dự án này? Phụ đề và bộ model TTS vẫn giữ nguyên.')) return
    await api.clearDubbingCache(activeProjectId)
    refreshAll()
    setStatusNotice('Đã dọn cache audio lồng tiếng của dự án.')
  }

  return (
    <div className="mx-auto max-w-6xl space-y-5 p-6">
      {/* Studio Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white flex items-center gap-2.5">
            <Mic className="h-6 w-6 text-[#315EFB]" />
            Lồng tiếng AI Tiếng Việt
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            1 giọng đọc nhất quán suốt video, giữ cảm xúc từ âm thanh gốc và lọc sạch giọng nói gốc.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {activeProjectId && (
            <Button size="sm" variant="outline" onClick={() => navigate(`/editor/${activeProjectId}`)}>
              <ArrowLeft className="h-3.5 w-3.5" /> Về trình chỉnh sửa
            </Button>
          )}
          <Select
            className="w-64"
            value={activeProjectId}
            onChange={(e) => navigate(e.target.value ? `/dubbing/${e.target.value}` : '/dubbing')}
          >
            {projects.length === 0 && <option value="">Chưa có dự án nào</option>}
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </Select>
          <Button
            size="sm"
            variant="secondary"
            onClick={() => setSystemPanelOpen((v) => !v)}
            title="Xem trạng thái Worker Local TTS, CPU/RAM và quản lý cache"
          >
            <Cpu className="h-3.5 w-3.5 text-[#7BA0FF]" />
            <span>Hệ thống: {effectiveSystemLabel}</span>
            {systemPanelOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          </Button>
        </div>
      </div>

      {/* Notices */}
      {(errorNotice || statusNotice) && (
        <div
          className={`flex items-center justify-between gap-3 rounded-xl border px-4 py-2.5 text-xs ${
            errorNotice
              ? 'border-rose-500/40 bg-rose-500/10 text-rose-200'
              : 'border-[#315EFB]/40 bg-[#315EFB]/10 text-[#BFD0FF]'
          }`}
        >
          <span>{errorNotice || statusNotice}</span>
          <button
            type="button"
            className="text-slate-400 hover:text-white cursor-pointer"
            onClick={() => {
              setErrorNotice(null)
              setStatusNotice(null)
            }}
          >
            Đóng
          </button>
        </div>
      )}

      {dp?.legacy_gemini_migrated && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" />
            <span>Dự án cũ đã được chuyển sang Local TTS miễn phí (VieNeu-TTS).</span>
          </div>
          <Button
            size="sm"
            variant="secondary"
            onClick={() => {
              updateSettingsMut.mutate({ clear_legacy_warning: true })
              generateMut.mutate({ force_regenerate: true })
            }}
          >
            <RotateCcw className="h-3.5 w-3.5" /> Tạo lại toàn bộ
          </Button>
        </div>
      )}

      {/* Optional System Details Drawer */}
      {(systemPanelOpen || workerState === 'ERROR') && (
        <LocalTtsManagerCard
          workerStatus={workerWrap?.worker}
          enginesData={enginesData}
          envData={enginesStatusData?.environment}
          activeProvider={activeProvider}
          activePrecision={activePrecision}
          projectCacheStats={dubState?.cache_stats}
          onClearProjectCache={activeProjectId ? handleClearProjectCache : undefined}
          onRefresh={refreshAll}
        />
      )}

      {!activeProjectId ? (
        <Card>
          <CardContent className="text-sm text-slate-400">
            Hãy tạo dự án và hoàn tất phụ đề tiếng Việt trước khi bắt đầu lồng tiếng.
          </CardContent>
        </Card>
      ) : dubLoading ? (
        <Card>
          <CardContent className="text-sm text-slate-400">Đang tải studio lồng tiếng...</CardContent>
        </Card>
      ) : (
        <>
          {/* BƯỚC 1: GIỌNG ĐỌC & CẢM XÚC */}
          <Card>
            <CardHeader className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[#315EFB] text-xs font-semibold text-white">
                  1
                </span>
                <div>
                  <CardTitle>Chọn giọng đọc &amp; Ngữ điệu</CardTitle>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Dùng 1 giọng đọc thống nhất cho toàn bộ video.
                  </p>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Button size="sm" variant="secondary" onClick={() => setVoiceLibraryOpen(true)}>
                  <Library className="h-3.5 w-3.5 text-[#7BA0FF]" />
                  Kho giọng ({voices.length})
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => setCloneModalOpen(true)}
                  disabled={!activeEngineMeta?.supports_local_wav_cloning}
                >
                  <Mic className="h-3.5 w-3.5" /> Clone giọng mới
                </Button>
              </div>
            </CardHeader>

            <CardContent className="space-y-4 text-xs">
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="space-y-1.5">
                  <Label>Giọng đọc chính toàn video</Label>
                  <div className="flex items-center gap-2">
                    <Select
                      className="flex-1"
                      value={dp?.default_voice_id || ''}
                      onChange={(e) =>
                        updateSettingsMut.mutate({ default_voice_id: e.target.value, mode: 'single_voice' })
                      }
                    >
                      {voices.map((v) => (
                        <option key={v.voice_id} value={v.voice_id}>
                          {v.voice_type === 'CLONED' ? '[Clone] ' : ''}
                          {v.display_name} {v.accent ? `(${v.accent})` : ''}
                        </option>
                      ))}
                    </Select>
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={previewVoiceMut.isPending || !dp?.default_voice_id}
                      onClick={() =>
                        dp?.default_voice_id &&
                        previewVoiceMut.mutate({
                          provider_id: activeProvider,
                          voice_id: dp.default_voice_id,
                          label: dp.default_voice_id,
                        })
                      }
                    >
                      <Volume2 className="h-3.5 w-3.5 text-[#7BA0FF]" /> Nghe thử
                    </Button>
                  </div>
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <Label className="mb-0">Tốc độ nói cơ bản</Label>
                    <span className="font-mono text-[#7BA0FF] tabular-nums">
                      {Number(dp?.default_speech_rate || 1).toFixed(2)}x
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.8}
                    max={1.3}
                    step={0.05}
                    value={Number(dp?.default_speech_rate || 1.0)}
                    onChange={(e) => updateSettingsMut.mutate({ default_speech_rate: Number(e.target.value) })}
                    className="w-full accent-[#315EFB] mt-2 cursor-pointer"
                  />
                </div>
              </div>

              {/* Expressive Prosody Toggle */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#232734] bg-[#0B0C10] p-3.5">
                <div className="flex items-start gap-3">
                  <AudioLines className="h-4 w-4 text-[#7BA0FF] mt-0.5 shrink-0" />
                  <div>
                    <div className="text-sm font-medium text-white">
                      Khớp cảm xúc &amp; ngữ điệu theo âm thanh gốc
                    </div>
                    <div className="text-[11px] text-slate-400 mt-0.5">
                      Tự động điều chỉnh nhịp ngắt nghỉ, lên xuống cao độ nhẹ và cường độ cảm xúc cho từng câu thay vì đọc đều như văn xuôi.
                    </div>
                  </div>
                </div>
                <Switch
                  checked={expressiveOn}
                  onChange={(v) =>
                    updateSettingsMut.mutate({ mix_settings: { ...mixSettings, expressive_mode: v } })
                  }
                />
              </div>

              {previewAudioUrl && (
                <div className="flex flex-wrap items-center gap-3 rounded-lg border border-[#315EFB]/35 bg-[#315EFB]/10 p-2.5">
                  <span className="font-medium text-[#9BB7FF]">Đang nghe thử: {previewLabel}</span>
                  <audio autoPlay controls src={previewAudioUrl} className="h-8 flex-1 min-w-[220px]" />
                </div>
              )}

              {/* Progressive Disclosure: Advanced Options */}
              <div className="pt-1">
                <button
                  type="button"
                  onClick={() => setVoiceAdvancedOpen((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-400 hover:text-white cursor-pointer"
                >
                  {voiceAdvancedOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                  Tùy chọn nâng cao
                </button>

                {voiceAdvancedOpen && (
                  <div className="mt-3 rounded-xl border border-[#232734] bg-[#0B0C10] p-4">
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div>
                        <Label>Độ chính xác CPU</Label>
                        <Select
                          value={activePrecision}
                          onChange={(e) => updateSettingsMut.mutate({ precision: e.target.value, mode: 'single_voice' })}
                        >
                          <option value="int8">INT8 (Nhanh, ~1.3 GB RAM — Khuyên dùng)</option>
                          <option value="fp32">FP32 (Chuẩn gốc, ~1.9 GB RAM)</option>
                        </Select>
                      </div>
                      <div>
                        <Label>Biểu cảm đầu câu toàn cục</Label>
                        <Select
                          value={dp?.default_style || 'neutral'}
                          onChange={(e) => updateSettingsMut.mutate({ default_style: e.target.value, mode: 'single_voice' })}
                        >
                          <option value="neutral">Tự động theo ngữ cảnh</option>
                          <option value="cười">Cười nhẹ ([cười])</option>
                          <option value="thở dài">Thở dài ([thở dài])</option>
                          <option value="hắng giọng">Hắng giọng ([hắng giọng])</option>
                        </Select>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </CardContent>
          </Card>

          {/* BƯỚC 2: TẠO LỒNG TIẾNG & DANH SÁCH CÂU */}
          <Card>
            <CardHeader className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[#315EFB] text-xs font-semibold text-white">
                  2
                </span>
                <div>
                  <CardTitle className="flex flex-wrap items-center gap-2">
                    <span>Tạo giọng lồng tiếng</span>
                    <Badge tone={counts.failed > 0 ? 'warning' : counts.completed === counts.total && counts.total > 0 ? 'success' : 'neutral'}>
                      {counts.completed}/{counts.total} câu đã xong
                    </Badge>
                    {counts.failed > 0 && <Badge tone="danger">{counts.failed} câu lỗi</Badge>}
                  </CardTitle>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {isJobRunning && activeJob ? (
                  <>
                    {activeJob.state === 'PAUSED' ? (
                      <Button
                        size="sm"
                        onClick={() =>
                          api.resumeDubbingJob(activeJob.id).then((job) => {
                            setActiveJob(job)
                            refetchWorker()
                            refetchDubState()
                          })
                        }
                      >
                        <Play className="h-3.5 w-3.5" /> Tiếp tục
                      </Button>
                    ) : (
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={() =>
                          api.pauseDubbingJob(activeJob.id).then((job) => {
                            setActiveJob(job)
                            refetchWorker()
                            refetchDubState()
                          })
                        }
                      >
                        <Pause className="h-3.5 w-3.5" /> Tạm dừng
                      </Button>
                    )}
                    <Button
                      size="sm"
                      variant="danger"
                      onClick={() =>
                        api.cancelDubbingJob(activeJob.id).then((job) => {
                          setActiveJob(job)
                          refetchWorker()
                          refetchDubState()
                        })
                      }
                    >
                      <Square className="h-3.5 w-3.5" /> Hủy
                    </Button>
                  </>
                ) : (
                  <>
                    <Button
                      size="sm"
                      disabled={generateMut.isPending}
                      onClick={() => generateMut.mutate({ force_regenerate: false })}
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      {counts.completed > 0 && counts.pending + counts.failed > 0
                        ? `Tạo tiếp (${counts.pending + counts.failed} câu)`
                        : 'Bắt đầu lồng tiếng'}
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={generateMut.isPending}
                      onClick={() => generateMut.mutate({ force_regenerate: true })}
                      title="Tạo lại toàn bộ giọng đọc và phân tích lại ngữ điệu"
                    >
                      <RotateCcw className="h-3.5 w-3.5" /> Tạo lại tất cả
                    </Button>
                  </>
                )}
              </div>
            </CardHeader>

            <CardContent className="space-y-3 text-xs">
              {showGenerateJobBanner && activeJob && (
                <div className="space-y-1.5 rounded-xl border border-[#232734] bg-[#0B0C10] p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium text-white">{activeJob.current_step_message}</span>
                    <div className="flex items-center gap-2">
                      <Badge tone={SEG_BADGE_TONE[activeJob.state] || 'neutral'}>
                        {JOB_STATE_LABEL[activeJob.state] || activeJob.state}
                      </Badge>
                      <span className="font-mono tabular-nums">{activeJob.progress_percent.toFixed(0)}%</span>
                    </div>
                  </div>
                  <ProgressBar value={activeJob.progress_percent} />
                  {activeJob.error_message && <div className="text-rose-300 pt-1">{activeJob.error_message}</div>}
                </div>
              )}

              <div className="flex items-center justify-between">
                <button
                  type="button"
                  onClick={() => setSentencesOpen((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-300 hover:text-white cursor-pointer"
                >
                  {sentencesOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                  Danh sách các câu thoại ({dubState?.segments?.length || 0} câu)
                </button>
              </div>

              {sentencesOpen && (
                <div className="space-y-2 max-h-[460px] overflow-y-auto pr-1">
                  {(dubState?.segments || []).map((seg: DubbingSegment) => {
                    const isEditing = editingSegId === seg.id
                    const emoId = seg.prosody?.emotion || 'neutral'
                    const emoLabel = seg.prosody?.emotion_vi || 'Tự nhiên'
                    const spokenDraft = segSpokenDrafts[seg.id] ?? (seg.prosody?.spoken_text || seg.translated_text || '')
                    return (
                      <div key={seg.id} className="rounded-xl border border-[#232734] bg-[#0B0C10] p-3 space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono font-semibold text-[#7BA0FF]">#{seg.segment_index}</span>
                            <span className="font-mono text-slate-400">
                              {formatTimecode(seg.start_ms / 1000)} → {formatTimecode(seg.end_ms / 1000)}
                            </span>
                            <Badge tone={SEG_BADGE_TONE[seg.generation_status] || 'neutral'}>
                              {SEG_STATUS_LABEL[seg.generation_status] || seg.generation_status}
                            </Badge>
                            {expressiveOn && seg.prosody && (
                              <Badge tone="accent">{emoLabel}</Badge>
                            )}
                          </div>

                          <div className="flex items-center gap-1.5">
                            {seg.has_audio && (
                              <Button
                                size="sm"
                                variant="outline"
                                onClick={() => setPlayingSegId(playingSegId === seg.id ? null : seg.id)}
                              >
                                <Volume2 className="h-3.5 w-3.5" /> Nghe
                              </Button>
                            )}
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={() => setEditingSegId(isEditing ? null : seg.id)}
                              title="Chỉnh cảm xúc hoặc cách ngắt câu khi đọc"
                            >
                              <Pencil className="h-3.5 w-3.5" /> Ngữ điệu
                            </Button>
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={async () => {
                                try {
                                  await api.updateDubbingSegment(activeProjectId, seg.id, {
                                    generation_status: seg.generation_status === 'SKIPPED' ? 'PENDING' : 'SKIPPED',
                                  })
                                  refetchDubState()
                                } catch (err: any) {
                                  setErrorNotice(err?.message || 'Không thể cập nhật trạng thái câu.')
                                }
                              }}
                            >
                              {seg.generation_status === 'SKIPPED' ? 'Khôi phục' : 'Bỏ câu'}
                            </Button>
                            <Button
                              size="sm"
                              variant="secondary"
                              onClick={async () => {
                                try {
                                  const job = await api.retryDubbingSegment(activeProjectId, seg.id)
                                  setActiveJob(job)
                                  refetchDubState()
                                } catch (err: any) {
                                  setErrorNotice(err?.message || 'Lỗi tạo lại câu này.')
                                }
                              }}
                            >
                              <RotateCcw className="h-3.5 w-3.5" /> Tạo lại
                            </Button>
                          </div>
                        </div>

                        <div className="text-slate-100 leading-relaxed">
                          {seg.translated_text || <span className="italic text-slate-500">(Trống)</span>}
                        </div>

                        {isEditing && (
                          <div className="rounded-lg border border-[#232734] bg-[#0E1016] p-3 space-y-2.5">
                            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                              <div>
                                <Label>Cảm xúc câu này</Label>
                                <Select
                                  value={emoId}
                                  onChange={async (e) => {
                                    await api.updateDubbingSegment(activeProjectId, seg.id, { emotion: e.target.value })
                                    refetchDubState()
                                  }}
                                >
                                  {EMOTION_OPTIONS.map((opt) => (
                                    <option key={opt.id} value={opt.id}>
                                      {opt.label}
                                    </option>
                                  ))}
                                </Select>
                              </div>
                              <div className="sm:col-span-2">
                                <Label>Cách ngắt nhịp đọc (giữ nguyên phụ đề hiển thị)</Label>
                                <div className="flex gap-2">
                                  <Input
                                    value={spokenDraft}
                                    onChange={(e) =>
                                      setSegSpokenDrafts((prev) => ({ ...prev, [seg.id]: e.target.value }))
                                    }
                                    placeholder="Ví dụ thêm dấu phẩy, ... hoặc [cười] / [thở dài]"
                                  />
                                  <Button
                                    size="sm"
                                    onClick={async () => {
                                      await api.updateDubbingSegment(activeProjectId, seg.id, { spoken_text: spokenDraft })
                                      const job = await api.retryDubbingSegment(activeProjectId, seg.id)
                                      setActiveJob(job)
                                      setEditingSegId(null)
                                      refetchDubState()
                                    }}
                                  >
                                    Lưu &amp; Tạo lại
                                  </Button>
                                </div>
                              </div>
                            </div>
                          </div>
                        )}

                        {seg.sync_warning && !seg.sync_warning.startsWith('OVERFLOW:') && (
                          <div className="text-[11px] text-amber-300 flex items-center gap-1.5">
                            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                            <span>{seg.sync_warning}</span>
                          </div>
                        )}
                        {seg.error_message && (
                          <div className="text-[11px] text-rose-300 rounded border border-rose-500/30 bg-rose-500/10 p-2">
                            {seg.error_message}
                          </div>
                        )}
                        {playingSegId === seg.id && seg.has_audio && (
                          <audio
                            autoPlay
                            controls
                            src={`/api/projects/${activeProjectId}/dubbing/segments/${seg.id}/audio?ts=${Date.now()}`}
                            className="w-full h-8"
                          />
                        )}
                      </div>
                    )
                  })}
                </div>
              )}
            </CardContent>
          </Card>

          {/* BƯỚC 3: ÂM THANH NỀN & XUẤT VIDEO */}
          <Card>
            <CardHeader className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[#315EFB] text-xs font-semibold text-white">
                  3
                </span>
                <div className="flex items-center gap-2">
                  <CardTitle>Âm thanh nền &amp; Xuất thành phẩm</CardTitle>
                  {dp?.mixed_audio_available && <Badge tone="success">Đã trộn sẵn sàng</Badge>}
                </div>
              </div>
              <Badge tone={dp?.separated_stems_available ? 'success' : 'accent'}>
                {dp?.separated_stems_available
                  ? 'Đã lọc sạch giọng gốc (Chỉ còn nhạc nền & SFX)'
                  : 'Mặc định: Tách giọng gốc · Giữ nhạc nền & hiệu ứng'}
              </Badge>
            </CardHeader>

            <CardContent className="space-y-4 text-xs">
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="rounded-xl border border-[#232734] bg-[#0B0C10] p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-white">Âm lượng giọng lồng tiếng</span>
                    <span className="font-mono text-[#7BA0FF] tabular-nums">
                      {Math.round(Number(mixSettings.tts_volume ?? 1) * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.2}
                    max={2.0}
                    step={0.05}
                    value={Number(mixSettings.tts_volume ?? 1.0)}
                    onChange={(e) =>
                      updateSettingsMut.mutate({ mix_settings: { ...mixSettings, tts_volume: Number(e.target.value) } })
                    }
                    className="w-full accent-[#315EFB] cursor-pointer"
                  />
                </div>

                <div className="rounded-xl border border-[#232734] bg-[#0B0C10] p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-white">Nhạc nền &amp; Hiệu ứng gốc (không giọng nói)</span>
                    <span className="font-mono text-[#7BA0FF] tabular-nums">{bgBedLevel}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={bgBedLevel / 100}
                    onChange={(e) => {
                      const val = Number(e.target.value)
                      updateSettingsMut.mutate({
                        mix_settings: { ...mixSettings, bg_volume: val, sfx_volume: val },
                      })
                    }}
                    className="w-full accent-[#315EFB] cursor-pointer"
                  />
                </div>
              </div>

              {/* Advanced Audio Controls */}
              <div>
                <button
                  type="button"
                  onClick={() => setAudioAdvancedOpen((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-400 hover:text-white cursor-pointer"
                >
                  {audioAdvancedOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                  Cân chỉnh âm thanh nâng cao (Track nguồn, Ducking, Limiter)
                </button>

                {audioAdvancedOpen && (
                  <div className="mt-3 grid grid-cols-1 gap-3 rounded-xl border border-[#232734] bg-[#0B0C10] p-3.5 sm:grid-cols-2">
                    <div>
                      <Label>Xử lý nền âm thanh gốc</Label>
                      <Select
                        value={mixSettings.source_mode || 'vocal_removed_bg'}
                        onChange={(e) =>
                          updateSettingsMut.mutate({ mix_settings: { ...mixSettings, source_mode: e.target.value } })
                        }
                      >
                        <option value="vocal_removed_bg">Loại bỏ giọng gốc · Chỉ giữ nhạc nền &amp; SFX (Mặc định)</option>
                        <option value="tts_only">Chỉ giọng lồng tiếng Tiếng Việt (Tắt nền hoàn toàn)</option>
                        <option value="original_ducking">Giữ âm thanh gốc + Tự hạ nhỏ khi có thoại</option>
                        <option value="separate_stem">Dùng track M&amp;E riêng (Không tự hạ âm lượng)</option>
                      </Select>
                    </div>

                    {audioTracks.length > 0 && mixSettings.source_mode !== 'tts_only' && (
                      <div>
                        <Label>Audio Track nguồn</Label>
                        <Select
                          value={String(mixSettings.selected_audio_stream ?? audioTracks[0].index)}
                          onChange={(e) =>
                            updateSettingsMut.mutate({
                              mix_settings: { ...mixSettings, selected_audio_stream: Number(e.target.value) },
                            })
                          }
                        >
                          {audioTracks.map((t) => (
                            <option key={t.index} value={String(t.index)}>
                              Track #{t.index} ({t.language || 'und'} · {t.codec || 'audio'})
                            </option>
                          ))}
                        </Select>
                      </div>
                    )}

                    <div className="flex items-center justify-between rounded-lg border border-[#232734] px-3 py-2">
                      <span>Tự hạ nhạc nền khi nói (Ducking)</span>
                      <Switch
                        checked={mixSettings.ducking_enabled !== false}
                        onChange={(v) =>
                          updateSettingsMut.mutate({ mix_settings: { ...mixSettings, ducking_enabled: v } })
                        }
                      />
                    </div>
                    <div className="flex items-center justify-between rounded-lg border border-[#232734] px-3 py-2">
                      <span>Chống rè / vỡ tiếng (Limiter)</span>
                      <Switch
                        checked={mixSettings.limiter_enabled !== false}
                        onChange={(v) =>
                          updateSettingsMut.mutate({ mix_settings: { ...mixSettings, limiter_enabled: v } })
                        }
                      />
                    </div>
                  </div>
                )}
              </div>

              {showMixJobBanner && activeJob && (
                <div className="space-y-1.5 rounded-xl border border-[#232734] bg-[#0B0C10] p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium text-white">{activeJob.current_step_message}</span>
                    <Badge tone={SEG_BADGE_TONE[activeJob.state] || 'neutral'}>{activeJob.state}</Badge>
                  </div>
                  <ProgressBar value={activeJob.progress_percent} />
                  {activeJob.error_message && <div className="text-rose-300 pt-1">{activeJob.error_message}</div>}
                </div>
              )}

              {dp?.mixed_audio_available && hasDubbedAudio && (
                <div className="rounded-xl border border-[#232734] bg-[#0B0C10] p-3 space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-slate-300 flex items-center gap-1.5">
                      <AudioWaveform className="h-3.5 w-3.5 text-[#7BA0FF]" />
                      Nghe thử bản lồng tiếng hoàn chỉnh
                    </span>
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={mixMut.isPending || !hasDubbedAudio}
                      onClick={() => mixMut.mutate()}
                    >
                      <RefreshCw className="h-3.5 w-3.5" /> Trộn lại nhanh
                    </Button>
                  </div>
                  <audio controls src={`/api/projects/${activeProjectId}/dubbing/mixed-audio?v=${dp.status}`} className="w-full h-9" />
                </div>
              )}

              {!hasDubbedAudio && (
                <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-amber-200">
                  Chưa có câu lồng tiếng nào — hãy bấm &ldquo;Bắt đầu lồng tiếng&rdquo; ở Bước 2 trước khi hòa âm hoặc xuất file.
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#232734] bg-[#0B0C10] p-3.5">
                <div className="flex flex-wrap items-center gap-2">
                  <Select
                    className="h-9 w-32 text-xs"
                    value={exportFormat}
                    onChange={(e) => setExportFormat(e.target.value as any)}
                  >
                    <option value="mp4">Video MP4</option>
                    <option value="mp3">Audio MP3</option>
                    <option value="wav">Audio WAV</option>
                    <option value="m4a">Audio M4A</option>
                  </Select>

                  {exportFormat === 'mp4' && (
                    <>
                      <Select
                        className="h-9 w-52 text-xs"
                        value={includeSubtitles}
                        onChange={(e) => setIncludeSubtitles(e.target.value as 'none' | 'soft' | 'burn_in')}
                      >
                        <option value="none">Chỉ lồng tiếng (Giữ video gốc)</option>
                        <option value="soft">Lồng tiếng + Phụ đề mềm</option>
                        <option value="burn_in">Lồng tiếng + Gắn cứng phụ đề</option>
                      </Select>
                      {includeSubtitles !== 'none' && (
                        <Select
                          className="h-9 w-28 text-xs"
                          value={subtitleContentMode}
                          onChange={(e) => setSubtitleContentMode(e.target.value as 'vietnamese' | 'bilingual' | 'original')}
                        >
                          <option value="vietnamese">Tiếng Việt</option>
                          <option value="bilingual">Song ngữ</option>
                          <option value="original">Bản gốc</option>
                        </Select>
                      )}
                      <label className="inline-flex items-center gap-1.5 text-xs text-slate-300 ml-1 cursor-pointer">
                        <Switch checked={keepOriginalTrack} onChange={setKeepOriginalTrack} />
                        Kèm track âm thanh gốc
                      </label>
                    </>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  {(!dp?.mixed_audio_available || !hasDubbedAudio) && (
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={mixMut.isPending || !hasDubbedAudio}
                      onClick={() => mixMut.mutate()}
                    >
                      <Sliders className="h-3.5 w-3.5" /> Trộn Audio
                    </Button>
                  )}
                  <Button
                    disabled={!dp?.mixed_audio_available || !hasDubbedAudio || exportMut.isPending}
                    onClick={() => exportMut.mutate()}
                  >
                    <Film className="h-4 w-4" /> {exportMut.isPending ? 'Đang xuất file...' : 'Xuất thành phẩm'}
                  </Button>
                </div>
              </div>

              {exportResult?.download_url && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-3 text-emerald-200">
                  <span>
                    Xuất xong: <strong>{exportResult.filename}</strong> ({Math.round((exportResult.file_size_bytes || 0) / 1024)} KB)
                    {exportResult.video_stream_copied ? ' · Video Copy (Không nén lại)' : ''}
                  </span>
                  <a
                    href={exportResult.download_url}
                    download={exportResult.filename}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
                  >
                    <Download className="h-3.5 w-3.5" /> Tải xuống
                  </a>
                </div>
              )}
            </CardContent>
          </Card>
        </>
      )}

      {activeProjectId && (
        <>
          <VoiceLibraryModal
            open={voiceLibraryOpen}
            onClose={() => setVoiceLibraryOpen(false)}
            projectId={activeProjectId}
            providerId={activeProvider}
            voices={voices}
            defaultVoiceId={dp?.default_voice_id}
            supportsLocalCloning={Boolean(activeEngineMeta?.supports_local_wav_cloning)}
            supportsZipImport={Boolean(activeEngineMeta?.supports_zip_voice_import)}
            previewAudioUrl={previewAudioUrl}
            previewLabel={previewLabel}
            previewPending={previewVoiceMut.isPending}
            onPreviewVoice={(v) =>
              previewVoiceMut.mutate({
                provider_id: v.provider_id,
                voice_id: v.voice_id,
                label: v.display_name,
              })
            }
            onSelectDefaultVoice={(voiceId) => updateSettingsMut.mutate({ default_voice_id: voiceId })}
            onOpenCloneModal={() => {
              setVoiceLibraryOpen(false)
              setCloneModalOpen(true)
            }}
            onRefreshVoices={() => {
              refetchVoices()
              refetchDubState()
            }}
            onNotice={setStatusNotice}
            onError={setErrorNotice}
          />

          <VoiceCloneModal
            open={cloneModalOpen}
            onClose={() => setCloneModalOpen(false)}
            projectId={activeProjectId}
            providerId={activeProvider}
            supportsLocalCloning={Boolean(activeEngineMeta?.supports_local_wav_cloning)}
            onCloned={() => {
              refetchVoices()
              setStatusNotice('Đã thêm giọng clone cục bộ vào danh sách giọng của dự án.')
            }}
          />
        </>
      )}
    </div>
  )
}
