import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Clock,
  Download,
  History,
  Languages,
  ListChecks,
  Maximize2,
  Merge,
  Mic,
  Minimize2,
  Move,
  Palette,
  PanelRightClose,
  PanelRightOpen,
  Plus,
  Redo2,
  Replace,
  RotateCcw,
  Save,
  Scissors,
  Search,
  Sparkles,
  Trash2,
  Undo2,
  Upload,
  Volume2,
  X,
} from 'lucide-react'
import { api, ProjectSummary, SubtitleSegment } from '../lib/api'
import {
  isTypingInTextField,
  matchesShortcut,
  mergeShortcutConfig,
} from '../lib/keyboardShortcuts'
import {
  BilingualOrder,
  DEFAULT_SUBTITLE_STYLE,
  DisplayContentMode,
  fromAssStyleConfig,
  getTightOcrRoiFallback,
  SubtitleStyleConfig,
  toAssStyleConfig,
} from '../lib/subtitleStyle'
import { buildNeighborOcrFallbackMap, computeAdaptiveMaskLayout, sanitizeOcrBboxForCue } from '../lib/adaptiveMask'
import {
  computeTextMetrics,
  formatRelativeDate,
  getActiveProjectIdSession,
  setActiveProjectIdSession,
  formatTimecode,
  parseTimecode,
} from '../lib/utils'
import {
  Badge,
  Button,
  Input,
  Label,
  Modal,
  Select,
} from '../components/ui/primitives'
import { ExportModal } from '../components/editor/ExportModal'
import { RetranslateModal } from '../components/editor/RetranslateModal'
import { VideoSubtitlePreview } from '../components/editor/VideoSubtitlePreview'
import { SubtitleStyleEditor } from '../components/editor/SubtitleStyleEditor'

const SUPPORTS_FIELD_SIZING =
  typeof window !== 'undefined' &&
  typeof CSS !== 'undefined' &&
  typeof CSS.supports === 'function' &&
  CSS.supports('field-sizing', 'content')

const AutoResizeTextarea: React.FC<{
  value: string
  onChange: (val: string) => void
  onFocus?: () => void
  placeholder?: string
  className?: string
}> = ({ value, onChange, onFocus, placeholder, className = '' }) => {
  const ref = useRef<HTMLTextAreaElement | null>(null)
  useLayoutEffect(() => {
    if (SUPPORTS_FIELD_SIZING) return
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.max(34, el.scrollHeight)}px`
  }, [value])
  return (
    <textarea
      ref={ref}
      rows={1}
      value={value}
      onFocus={onFocus}
      onChange={(e) => onChange(e.target.value)}
      placeholder={placeholder}
      className={`auto-resize-ta w-full overflow-hidden resize-none rounded-lg border border-[#232734] bg-[#0B0C10]/85 px-2.5 py-1.5 text-xs leading-relaxed text-white focus:border-[#315EFB] focus:outline-none ${className}`}
    />
  )
}

interface SegmentCardActions {
  registerRef: (id: string, el: HTMLDivElement | null) => void
  selectAndJump: (seg: SubtitleSegment) => void
  setDraftStart: (v: string) => void
  setDraftEnd: (v: string) => void
  commitTimeEdits: (seg: SubtitleSegment) => void
  openRetranslate: (seg: SubtitleSegment) => void
  toggleHistory: (id: string) => void
  splitSegment: (seg: SubtitleSegment) => void
  mergeWithNext: (seg: SubtitleSegment) => void
  deleteSegment: (id: string) => void
  fieldEdit: (id: string, field: 'original_text' | 'translated_text', value: string) => void
  focusTranslation: (id: string, currentVal: string) => void
  restoreTranslation: (id: string) => void
  assignSpeaker: (subtitleSegId: string, speakerUuid: string | null) => void
  overrideVoice: (subtitleSegId: string, voiceId: string | null) => void
  playOrigSample: (seg: SubtitleSegment) => void
}

interface SegmentCardProps {
  seg: SubtitleSegment
  isSelected: boolean
  isCurrent: boolean
  isHistoryOpen: boolean
  draftStart: string
  draftEnd: string
  maxLinesLimit: number
  maxCharsLimit: number
  targetCpsMax: number
  initialTransValue?: string
  historyItems?: Array<{ id: string; summary: string; created_at: string }>
  speakerOptions?: Array<{ speaker_uuid: string; display_name: string; voice_id: string }>
  voiceOptions?: Array<{ voice_id: string; display_name: string }>
  dubMeta?: { speaker_uuid?: string | null; voice_id?: string; voice_override_id?: string | null; diarization_status?: string }
  actionsRef: React.RefObject<SegmentCardActions>
}

const SubtitleSegmentCard = React.memo<SegmentCardProps>(
  ({
    seg,
    isSelected,
    isCurrent,
    isHistoryOpen,
    draftStart,
    draftEnd,
    maxLinesLimit,
    maxCharsLimit,
    targetCpsMax,
    initialTransValue,
    historyItems,
    speakerOptions,
    voiceOptions,
    dubMeta,
    actionsRef,
  }) => {
    const metrics = useMemo(
      () => computeTextMetrics(seg.translated_text, seg.start_seconds, seg.end_seconds),
      [seg.translated_text, seg.start_seconds, seg.end_seconds]
    )
    const cpsAlert = metrics.cps > targetCpsMax
    const lineAlert = metrics.lineCount > maxLinesLimit || metrics.maxLineChars > maxCharsLimit
    const showRestore = initialTransValue !== undefined && initialTransValue !== seg.translated_text

    return (
      <div
        ref={(el) => actionsRef.current.registerRef(seg.id, el)}
        onClick={() => actionsRef.current.selectAndJump(seg)}
        className={`cursor-pointer rounded-xl border p-3 transition-colors ${
          isSelected
            ? 'border-[#315EFB] bg-[#315EFB]/12'
            : isCurrent
              ? 'subtitle-card-cv border-emerald-500/40 bg-emerald-500/5'
              : 'subtitle-card-cv border-[#232734] bg-[#12141B] hover:border-[#32384B]'
        }`}
      >
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono font-semibold text-[#7BA0FF]">#{seg.segment_index}</span>
            {isSelected ? (
              <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                <Input
                  className="h-6 w-24 font-mono text-[10px]"
                  value={draftStart}
                  onChange={(e) => actionsRef.current.setDraftStart(e.target.value)}
                  onBlur={() => actionsRef.current.commitTimeEdits(seg)}
                />
                <span className="text-slate-500">→</span>
                <Input
                  className="h-6 w-24 font-mono text-[10px]"
                  value={draftEnd}
                  onChange={(e) => actionsRef.current.setDraftEnd(e.target.value)}
                  onBlur={() => actionsRef.current.commitTimeEdits(seg)}
                />
              </div>
            ) : (
              <span className="font-mono text-slate-300">
                {formatTimecode(seg.start_seconds)} → {formatTimecode(seg.end_seconds)}
              </span>
            )}
            {isCurrent && <Badge tone="success">Đang phát</Badge>}
            {isSelected && <Badge tone="accent">Đang chọn</Badge>}
            <Badge tone="neutral">{metrics.duration.toFixed(2)}s</Badge>
            <Badge tone={lineAlert ? 'warning' : 'neutral'}>
              {metrics.lineCount}d · {metrics.maxLineChars}/{maxCharsLimit}kt
            </Badge>
            <Badge tone={cpsAlert ? 'danger' : 'neutral'}>{metrics.cps} CPS</Badge>
            {seg.original_text && !seg.translated_text && <Badge tone="danger">Thiếu bản dịch</Badge>}
            {dubMeta?.diarization_status === 'ambiguous' && (
              <Badge tone="warning">Chưa rõ người nói</Badge>
            )}
            {dubMeta?.voice_override_id && (
              <Badge tone="accent">Giọng riêng: {dubMeta.voice_override_id}</Badge>
            )}
          </div>

          <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
            {speakerOptions && speakerOptions.length > 0 && (
              <select
                className="h-6 max-w-[115px] rounded border border-[#2A3042] bg-[#0B0C10] px-1.5 text-[10px] text-slate-200 focus:border-[#315EFB] focus:outline-none cursor-pointer"
                value={dubMeta?.speaker_uuid || ''}
                title="Đổi người nói (không cần dịch lại)"
                onChange={(e) => actionsRef.current.assignSpeaker(seg.id, e.target.value || null)}
              >
                <option value="">Chưa rõ</option>
                {speakerOptions.map((sp) => (
                  <option key={sp.speaker_uuid} value={sp.speaker_uuid}>
                    {sp.display_name}
                  </option>
                ))}
              </select>
            )}
            {speakerOptions && speakerOptions.length > 0 && voiceOptions && voiceOptions.length > 0 && (
              <select
                className="h-6 max-w-[105px] rounded border border-[#2A3042] bg-[#0B0C10] px-1.5 text-[10px] text-[#9BB7FF] focus:border-[#315EFB] focus:outline-none cursor-pointer"
                value={dubMeta?.voice_override_id || ''}
                title="Đổi giọng Việt riêng cho câu này"
                onChange={(e) => actionsRef.current.overrideVoice(seg.id, e.target.value || null)}
              >
                <option value="">{dubMeta?.voice_id || 'Mặc định'}</option>
                {voiceOptions.map((v) => (
                  <option key={v.voice_id} value={v.voice_id}>
                    Riêng: {v.display_name}
                  </option>
                ))}
              </select>
            )}
            {speakerOptions && speakerOptions.length > 0 && (
              <button
                type="button"
                onClick={() => actionsRef.current.playOrigSample(seg)}
                className="rounded p-1 text-slate-400 hover:bg-[#1E2330] hover:text-[#7BA0FF] cursor-pointer"
                title="Nghe âm thanh gốc câu này"
              >
                <Volume2 className="h-3.5 w-3.5" />
              </button>
            )}
            <button
              type="button"
              onClick={() => actionsRef.current.openRetranslate(seg)}
              className="rounded p-1 text-slate-400 hover:bg-[#1E2330] hover:text-[#7BA0FF]"
              title="Dịch lại câu này (Đổi Model)"
            >
              <Sparkles className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => actionsRef.current.toggleHistory(seg.id)}
              className="rounded p-1 text-slate-400 hover:bg-[#1E2330] hover:text-white"
              title="Xem lịch sử câu này"
            >
              <History className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => actionsRef.current.splitSegment(seg)}
              className="rounded p-1 text-slate-400 hover:bg-[#1E2330] hover:text-white"
              title="Tách thành 2 câu"
            >
              <Scissors className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => actionsRef.current.mergeWithNext(seg)}
              className="rounded p-1 text-slate-400 hover:bg-[#1E2330] hover:text-white"
              title="Gộp với câu tiếp theo"
            >
              <Merge className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => actionsRef.current.deleteSegment(seg.id)}
              className="rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-300"
              title="Xóa câu này"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-2 md:grid-cols-2 text-xs" onClick={(e) => e.stopPropagation()}>
          <div>
            <AutoResizeTextarea
              value={seg.original_text}
              onChange={(val) => actionsRef.current.fieldEdit(seg.id, 'original_text', val)}
              placeholder="(Văn bản gốc...)"
              className="bg-[#0B0C10]/70 text-slate-200"
            />
          </div>
          <div>
            <AutoResizeTextarea
              value={seg.translated_text}
              onFocus={() => actionsRef.current.focusTranslation(seg.id, seg.translated_text)}
              onChange={(val) => actionsRef.current.fieldEdit(seg.id, 'translated_text', val)}
              placeholder="(Nhập bản dịch tiếng Việt trực tiếp...)"
            />
          </div>
        </div>

        {showRestore && (
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px]" onClick={(e) => e.stopPropagation()}>
            <Button size="sm" variant="ghost" onClick={() => actionsRef.current.restoreTranslation(seg.id)}>
              <RotateCcw className="h-3 w-3" /> Khôi phục
            </Button>
          </div>
        )}

        {isHistoryOpen && (
          <div
            className="mt-2 space-y-1 rounded border border-[#232734] bg-[#0B0C10] p-2 text-[11px]"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="font-medium text-slate-300">Lịch sử liên quan câu #{seg.segment_index}:</div>
            {!historyItems || historyItems.length === 0 ? (
              <div className="text-slate-500">Chưa có lịch sử riêng cho câu này.</div>
            ) : (
              historyItems.slice(0, 8).map((h) => (
                <div key={h.id} className="flex items-center justify-between text-slate-300">
                  <span>{h.summary}</span>
                  <span className="text-[10px] text-slate-500">{formatRelativeDate(h.created_at)}</span>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    )
  }
)

export function SubtitleEditorPage() {
  const { projectId: routeProjectId } = useParams()
  const navigate = useNavigate()
  const qc = useQueryClient()

  const { data: projects = [] } = useQuery({
    queryKey: ['projects'],
    queryFn: api.listProjects,
  })

  const sessionProjId = getActiveProjectIdSession()
  const fallbackProjId = projects.some((p) => p.id === sessionProjId) ? sessionProjId : (projects[0]?.id || '')
  const activeProjectId = routeProjectId || fallbackProjId
  const activeProject: ProjectSummary | undefined = projects.find((p) => p.id === activeProjectId)

  useEffect(() => {
    if (activeProjectId) setActiveProjectIdSession(activeProjectId)
  }, [activeProjectId])

  const { data: subData, isLoading: subsLoading } = useQuery({
    queryKey: ['subtitles', activeProjectId],
    queryFn: () => api.getProjectSubtitles(activeProjectId),
    enabled: Boolean(activeProjectId),
  })

  const { data: dubbingSummary } = useQuery({
    queryKey: ['dubbing-summary', activeProjectId],
    queryFn: () => api.getProjectDubbingSummary(activeProjectId),
    enabled: Boolean(activeProjectId),
    retry: false,
  })
  const { data: speakerState, refetch: refetchSpeakers } = useQuery({
    queryKey: ['project-speakers', activeProjectId],
    queryFn: () => api.getProjectSpeakers(activeProjectId),
    enabled: Boolean(activeProjectId),
    retry: false,
  })
  const { data: fullDubbingForEditor, refetch: refetchFullDubEditor } = useQuery({
    queryKey: ['dubbing-project', activeProjectId],
    queryFn: () => api.getProjectDubbing(activeProjectId),
    enabled: Boolean(activeProjectId && (speakerState?.speakers?.length || 0) > 0),
    retry: false,
  })
  const { data: editorVoicesRes } = useQuery({
    queryKey: ['dubbing-voices', 'vieneu', activeProjectId],
    queryFn: () => api.listDubbingVoices({ provider_id: 'vieneu', project_id: activeProjectId }),
    enabled: Boolean(activeProjectId && (speakerState?.speakers?.length || 0) > 0),
    retry: false,
  })
  const editorSpeakerOptions = useMemo(
    () => (speakerState?.speakers || []).map((s) => ({ speaker_uuid: s.speaker_uuid, display_name: s.display_name, voice_id: s.voice_id })),
    [speakerState?.speakers]
  )
  const editorVoiceOptions = useMemo(
    () => (editorVoicesRes?.voices || []).map((v) => ({ voice_id: v.voice_id, display_name: v.display_name })),
    [editorVoicesRes?.voices]
  )
  const dubMetaBySubId = useMemo(() => {
    const m = new Map<string, { speaker_uuid?: string | null; voice_id?: string; voice_override_id?: string | null; diarization_status?: string }>()
    for (const ds of fullDubbingForEditor?.segments || []) {
      m.set(ds.subtitle_segment_id, {
        speaker_uuid: ds.speaker_uuid,
        voice_id: ds.voice_id,
        voice_override_id: ds.voice_override_id,
        diarization_status: ds.diarization_status,
      })
    }
    return m
  }, [fullDubbingForEditor?.segments])
  const origSampleAudioRef = useRef<HTMLAudioElement | null>(null)
  const hasSingleDub = Boolean(dubbingSummary?.mixed_single_audio_available)
  const hasMultiDub = Boolean(dubbingSummary?.mixed_multi_audio_available)
  const dubMixedAvailable = hasSingleDub || hasMultiDub
  const [dubPreviewMode, setDubPreviewMode] = useState<'single_voice' | 'multi_speaker'>('single_voice')
  const effectiveDubPreviewMode: 'single_voice' | 'multi_speaker' =
    dubPreviewMode === 'multi_speaker' && hasMultiDub
      ? 'multi_speaker'
      : hasSingleDub
      ? 'single_voice'
      : 'multi_speaker'
  const dubbedSubSegIds = useMemo(
    () => new Set<string>(dubbingSummary?.dubbed_subtitle_segment_ids || []),
    [dubbingSummary?.dubbed_subtitle_segment_ids]
  )
  const dubSourceMode = dubbingSummary?.source_mode || 'vocal_removed_bg'
  const [dubDemoActive, setDubDemoActive] = useState(false)
  const [dubAudioBust, setDubAudioBust] = useState(0)
  const [remuxingTtsOnly, setRemuxingTtsOnly] = useState(false)
  const dubAudioRef = useRef<HTMLAudioElement | null>(null)

  const { data: changeHistory = [], refetch: refetchHistory } = useQuery({
    queryKey: ['history', activeProjectId],
    queryFn: () => api.listHistory(activeProjectId),
    enabled: Boolean(activeProjectId),
  })

  const { data: appSettings } = useQuery({
    queryKey: ['app-settings'],
    queryFn: api.getSettings,
  })

  const maxLinesLimit = Number(appSettings?.subtitle_max_lines ?? 2)
  const maxCharsLimit = Number(appSettings?.subtitle_max_chars_per_line ?? 54)
  const targetCpsMax = Number(appSettings?.subtitle_target_cps_max ?? 20)

  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem('vietdub_editor_sidebar_collapsed') === '1'
    } catch {
      return false
    }
  })
  const [videoExpanded, setVideoExpanded] = useState(false)
  const [positionEditMode, setPositionEditMode] = useState(false)
  const [showHistoryDrawer, setShowHistoryDrawer] = useState(false)
  const [openSegHistoryId, setOpenSegHistoryId] = useState<string | null>(null)
  const initialTransRef = useRef<Record<string, string>>({})

  useEffect(() => {
    try {
      window.localStorage.setItem('vietdub_editor_sidebar_collapsed', sidebarCollapsed ? '1' : '0')
    } catch {
      // ignore storage errors
    }
  }, [sidebarCollapsed])

  useEffect(() => {
    if (!videoExpanded) return
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setVideoExpanded(false)
      }
    }
    window.addEventListener('keydown', onEsc)
    return () => window.removeEventListener('keydown', onEsc)
  }, [videoExpanded])

  const [segments, setSegments] = useState<SubtitleSegment[]>([])
  const autoExtendedCpsKeyRef = useRef<string>('')
  const [selectedId, setSelectedId] = useState<string>('')
  const [saveState, setSaveState] = useState<'saved' | 'saving' | 'dirty'>('saved')
  const [styleSaveStatus, setStyleSaveStatus] = useState<'saved' | 'saving' | 'error'>('saved')
  const [errorNotice, setErrorNotice] = useState<string | null>(null)
  const [successNotice, setSuccessNotice] = useState<string | null>(null)
  const [dubRemixNeeded, setDubRemixNeeded] = useState(false)
  const [dubRemixPending, setDubRemixPending] = useState(false)

  // Video & Timeline & Style state
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const listContainerRef = useRef<HTMLDivElement | null>(null)
  const [currentTime, setCurrentTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [overlayMode, setOverlayMode] = useState<DisplayContentMode>('bilingual')
  const [contextPadSeconds, setContextPadSeconds] = useState<number>(2)
  const [replayUntilSeconds, setReplayUntilSeconds] = useState<number | null>(null)
  const [timelineZoom, setTimelineZoom] = useState(1)
  const [rightPanel, setRightPanel] = useState<'subtitles' | 'style'>('subtitles')
  const toggleRightPanel = (panel: 'style') => {
    setRightPanel((prev) => (prev === panel ? 'subtitles' : panel))
    setSidebarCollapsed(false)
  }
  const [projectStyle, setProjectStyle] = useState<SubtitleStyleConfig>(DEFAULT_SUBTITLE_STYLE)
  const [styleScope, setStyleScope] = useState<'project' | 'segment'>('project')
  const styleLoadedRef = useRef<string>('')

  // Inline translation edit state
  const [directEditingTranslation, setDirectEditingTranslation] = useState(false)
  const [directTranslationDraft, setDirectTranslationDraft] = useState('')

  // Filters & Search/Replace
  const [filterMode, setFilterMode] = useState<'all' | 'untranslated' | 'low_confidence' | 'warnings' | 'too_long'>('all')
  const [searchQuery, setSearchQuery] = useState('')
  const [replaceQuery, setReplaceQuery] = useState('')
  const [replaceTarget, setReplaceTarget] = useState<'translated_text' | 'original_text' | 'both'>('translated_text')
  const [showBulkBar, setShowBulkBar] = useState(false)
  const [shiftSeconds, setShiftSeconds] = useState('0.5')

  const [draftStart, setDraftStart] = useState('')
  const [draftEnd, setDraftEnd] = useState('')
  const [exportOpen, setExportOpen] = useState(false)
  const [retranslateOpen, setRetranslateOpen] = useState(false)
  const [retranslateConfig, setRetranslateConfig] = useState<{
    scope: 'all' | 'untranslated_or_flagged' | 'selected'
    segs: SubtitleSegment[]
  }>({ scope: 'all', segs: [] })

  const saveTimersRef = useRef<Record<string, number>>({})
  const pendingPatchesRef = useRef<Record<string, Partial<SubtitleSegment>>>({})
  const segmentCardRefs = useRef<Record<string, HTMLDivElement | null>>({})
  const styleSaveTimerRef = useRef<number | null>(null)
  const shortcutConfig = useMemo(() => mergeShortcutConfig(appSettings), [appSettings])
  const [volumePct, setVolumePct] = useState(100)
  const [isMuted, setIsMuted] = useState(false)

  const effectiveDuration = Math.max(1, duration || (segments[segments.length - 1]?.end_seconds ?? 60))

  useEffect(() => {
    if (subData?.segments) {
      setSegments(subData.segments)
      if (subData.segments.length > 0 && !subData.segments.some((s) => s.id === selectedId)) {
        setSelectedId(subData.segments[0].id)
      }
      setSaveState('saved')
    } else {
      setSegments([])
    }
  }, [subData, activeProjectId])

  useEffect(() => {
    setDubDemoActive(false)
  }, [activeProjectId])

  useEffect(() => {
    const audio = dubAudioRef.current
    const video = videoRef.current
    if (!dubDemoActive || !dubMixedAvailable) {
      if (audio) audio.pause()
      if (video) video.muted = isMuted
      return
    }
    if (video) {
      video.muted = true
    }
    if (!audio) return
    audio.muted = isMuted
    audio.volume = Math.max(0, Math.min(1, volumePct / 100))
    if (Math.abs(audio.currentTime - currentTime) > 0.35) {
      audio.currentTime = currentTime
    }
    if (isPlaying) {
      void audio.play().catch(() => {})
    } else {
      audio.pause()
    }
  }, [dubDemoActive, dubMixedAvailable, isPlaying, currentTime, volumePct, isMuted])

  const isBurnedInOcrProject = useMemo(
    () =>
      Boolean(
        activeProject?.media?.has_burned_in_subtitles ||
          activeProject?.media?.detected_case === 'CASE_C_BURNED_IN_OCR' ||
          subData?.active_track?.source_kind === 'ocr' ||
          (subData?.segments || []).some((s) => Boolean(s.bbox))
      ),
    [activeProject?.media, subData]
  )

  const tightFallbackOcrBbox = useMemo(
    () => getTightOcrRoiFallback(activeProject?.media),
    [activeProject?.media]
  )
  const neighborFallbackMap = useMemo(
    () => buildNeighborOcrFallbackMap(segments),
    [segments]
  )

  // Load persisted project/track subtitle style cleanly
  useEffect(() => {
    if (!activeProjectId) return
    const rawProjectOrTrackStyle =
      (subData?.style_config && Object.keys(subData.style_config).length > 0
        ? subData.style_config
        : null) ||
      (activeProject?.subtitle_style && Object.keys(activeProject.subtitle_style).length > 0
        ? activeProject.subtitle_style
        : null)
    const rawStyle = rawProjectOrTrackStyle || appSettings?.ass_style || null

    const hasCustomStyle = Boolean(rawProjectOrTrackStyle)
    const loadKey = `${activeProjectId}:${Boolean(subData)}:${Boolean(activeProject?.subtitle_style)}:${
      hasCustomStyle ? 'custom' : `${Boolean(appSettings?.ass_style)}:${isBurnedInOcrProject}`
    }`
    if (styleLoadedRef.current !== loadKey) {
      const parsed = fromAssStyleConfig(rawStyle, DEFAULT_SUBTITLE_STYLE)
      setProjectStyle(parsed)
      styleLoadedRef.current = loadKey
      setStyleSaveStatus('saved')
    }
  }, [activeProjectId, subData, activeProject?.subtitle_style, appSettings, isBurnedInOcrProject])

  useEffect(() => {
    if (activeProject?.media?.duration_seconds) {
      setDuration(activeProject.media.duration_seconds)
    }
  }, [activeProject])

  const selectedSegment = useMemo(
    () => segments.find((s) => s.id === selectedId) || null,
    [segments, selectedId]
  )

  useEffect(() => {
    if (selectedSegment) {
      setDraftStart(formatTimecode(selectedSegment.start_seconds))
      setDraftEnd(formatTimecode(selectedSegment.end_seconds))
      setDirectEditingTranslation(false)
    }
  }, [selectedSegment?.id, selectedSegment?.start_seconds, selectedSegment?.end_seconds])

  const activeCueAtPlayhead = useMemo(() => {
    return segments.find((s) => currentTime >= s.start_seconds - 0.025 && currentTime <= s.end_seconds) || null
  }, [segments, currentTime])

  const scrollSegmentIntoView = useCallback((segId: string, behavior: ScrollBehavior = 'smooth') => {
    const container = listContainerRef.current
    const card = segmentCardRefs.current[segId]
    if (!container || !card) return
    const containerRect = container.getBoundingClientRect()
    const cardRect = card.getBoundingClientRect()
    const relTop = cardRect.top - containerRect.top + container.scrollTop
    const targetScrollTop = Math.max(0, relTop - container.clientHeight / 2 + card.clientHeight / 2)
    container.scrollTo({ top: targetScrollTop, behavior })
  }, [])

  const prevRightPanelRef = useRef(rightPanel)
  useEffect(() => {
    if (prevRightPanelRef.current !== 'subtitles' && rightPanel === 'subtitles' && selectedId) {
      let inner = 0
      const outer = requestAnimationFrame(() => {
        inner = requestAnimationFrame(() => scrollSegmentIntoView(selectedId, 'auto'))
      })
      prevRightPanelRef.current = rightPanel
      return () => {
        cancelAnimationFrame(outer)
        cancelAnimationFrame(inner)
      }
    }
    prevRightPanelRef.current = rightPanel
  }, [rightPanel, selectedId, scrollSegmentIntoView])

  // Auto-scroll subtitle list to keep the currently playing line centered like synced lyrics
  useEffect(() => {
    if (!isPlaying || !activeCueAtPlayhead?.id) return
    const activeTag = document.activeElement?.tagName
    if (activeTag === 'TEXTAREA' || activeTag === 'INPUT') return
    scrollSegmentIntoView(activeCueAtPlayhead.id)
  }, [isPlaying, activeCueAtPlayhead?.id, scrollSegmentIntoView])

  const canUndo = useMemo(() => changeHistory.some((h) => !h.is_undone), [changeHistory])
  const canRedo = useMemo(() => changeHistory.some((h) => h.is_undone), [changeHistory])

  const filteredSegments = useMemo(() => {
    return segments.filter((s) => {
      if (filterMode === 'untranslated' && s.translated_text.trim() !== '') return false
      if (filterMode === 'low_confidence' && (s.confidence === null || s.confidence === undefined || s.confidence >= 0.75)) {
        return false
      }
      if (filterMode === 'warnings' && s.validation_issues.length === 0 && s.review_status !== 'warning' && s.review_status !== 'pending') {
        return false
      }
      if (filterMode === 'too_long') {
        const m = computeTextMetrics(s.translated_text, s.start_seconds, s.end_seconds)
        if (m.lineCount <= maxLinesLimit && m.maxLineChars <= maxCharsLimit && m.cps <= targetCpsMax) {
          return false
        }
      }
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase()
        if (!s.original_text.toLowerCase().includes(q) && !s.translated_text.toLowerCase().includes(q)) {
          return false
        }
      }
      return true
    })
  }, [segments, filterMode, searchQuery, maxLinesLimit, maxCharsLimit, targetCpsMax])

  // Preserve scroll position helper around segment interactions / approvals
  const preserveListScroll = useCallback((fn: () => void) => {
    const prevTop = listContainerRef.current?.scrollTop ?? null
    fn()
    if (prevTop !== null) {
      requestAnimationFrame(() => {
        if (listContainerRef.current) {
          listContainerRef.current.scrollTop = prevTop
        }
      })
    }
  }, [])

  const seekTo = useCallback((seconds: number, pauseVideo = false) => {
    const t = Math.max(0, seconds)
    setReplayUntilSeconds(null)
    setCurrentTime(t)
    const vid = videoRef.current
    if (vid) {
      if (pauseVideo && !vid.paused) {
        vid.pause()
      }
      vid.currentTime = t
    }
  }, [])

  const selectAndJump = useCallback(
    (seg: SubtitleSegment, scrollList = false) => {
      if (scrollList) {
        setSelectedId(seg.id)
        seekTo(seg.start_seconds, true)
        requestAnimationFrame(() => scrollSegmentIntoView(seg.id))
      } else {
        preserveListScroll(() => {
          setSelectedId(seg.id)
          seekTo(seg.start_seconds, true)
        })
      }
    },
    [preserveListScroll, seekTo, scrollSegmentIntoView]
  )

  // Requirement 3.2: Context Replay (±pre/post seconds around selected sentence with original audio)
  const playSelectedWithContext = useCallback(
    (seg: SubtitleSegment) => {
      const vid = videoRef.current
      const startWin = Math.max(0, seg.start_seconds - contextPadSeconds)
      const endWin = seg.end_seconds + contextPadSeconds
      setReplayUntilSeconds(endWin)
      setCurrentTime(startWin)
      if (vid) {
        vid.currentTime = startWin
        vid.play().catch(() => {})
      }
    },
    [contextPadSeconds]
  )

  const segmentEditorStyleInfo = useMemo(() => {
    const seg = selectedSegment
    const rawSegBase =
      styleScope === 'segment' && seg?.style_override
        ? fromAssStyleConfig(seg.style_override, projectStyle)
        : projectStyle

    if (styleScope !== 'segment' || !seg) {
      return { style: projectStyle, baseFontSize: projectStyle.fontSize, autoScaledFrom: null as number | null }
    }

    const orig = (seg.original_text || '').trim()
    const trans = (seg.translated_text || '').trim()
    let primaryText = ''
    let secondaryText = ''
    if (overlayMode === 'original') {
      primaryText = orig || trans
    } else if (overlayMode === 'vietnamese') {
      primaryText = trans || orig
    } else {
      if (rawSegBase.bilingualOrder === 'original_first') {
        primaryText = orig || trans
        secondaryText = trans && trans !== orig ? trans : ''
      } else {
        primaryText = trans || orig
        secondaryText = orig && orig !== primaryText ? orig : ''
      }
    }

    if (!primaryText || rawSegBase.manualFontSize) {
      return { style: rawSegBase, baseFontSize: rawSegBase.fontSize, autoScaledFrom: null as number | null }
    }

    const canvasW = activeProject?.media?.width || 1280
    const canvasH = activeProject?.media?.height || 720
    const scaleY = Math.max(0.15, canvasH / 480)
    const layout = computeAdaptiveMaskLayout({
      primaryText,
      secondaryText,
      style: rawSegBase,
      canvasW,
      canvasH,
      ocrBbox: sanitizeOcrBboxForCue(
        seg.bbox,
        orig || trans || primaryText,
        neighborFallbackMap.get(seg.id) ?? tightFallbackOcrBbox ?? null
      ),
    })
    const effectiveFontSize = Math.max(10, Math.min(96, Math.round(layout.fontPx / (scaleY * 0.72))))
    if (effectiveFontSize !== rawSegBase.fontSize) {
      return {
        style: { ...rawSegBase, fontSize: effectiveFontSize },
        baseFontSize: rawSegBase.fontSize,
        autoScaledFrom: rawSegBase.fontSize,
      }
    }
    return { style: rawSegBase, baseFontSize: rawSegBase.fontSize, autoScaledFrom: null as number | null }
  }, [styleScope, selectedSegment, projectStyle, overlayMode, activeProject?.media?.width, activeProject?.media?.height, tightFallbackOcrBbox, neighborFallbackMap])

  const handleStyleChange = useCallback(
    async (next: SubtitleStyleConfig, immediate = false) => {
      if (styleScope === 'segment' && selectedSegment) {
        const fontEdited = Number(next.fontSize) !== Number(segmentEditorStyleInfo.style.fontSize)
        const normalizedNext: SubtitleStyleConfig = fontEdited
          ? { ...next, manualFontSize: true }
          : {
              ...next,
              fontSize: segmentEditorStyleInfo.baseFontSize,
              manualFontSize: segmentEditorStyleInfo.style.manualFontSize ?? false,
            }
        const assOverride = toAssStyleConfig(normalizedNext)
        setSegments((prev) =>
          prev.map((s) => (s.id === selectedSegment.id ? { ...s, style_override: assOverride } : s))
        )
        setStyleSaveStatus('saving')
        if (styleSaveTimerRef.current) {
          window.clearTimeout(styleSaveTimerRef.current)
          styleSaveTimerRef.current = null
        }
        const doSaveSeg = async () => {
          try {
            await api.updateSegment(selectedSegment.id, { style_override: assOverride })
            setStyleSaveStatus('saved')
          } catch (err) {
            setStyleSaveStatus('error')
            setErrorNotice((err as Error).message)
          }
        }
        if (immediate) await doSaveSeg()
        else styleSaveTimerRef.current = window.setTimeout(doSaveSeg, 350)
        return
      }

      setProjectStyle(next)
      if (!activeProjectId) return
      setStyleSaveStatus('saving')
      if (styleSaveTimerRef.current) {
        window.clearTimeout(styleSaveTimerRef.current)
        styleSaveTimerRef.current = null
      }
      const doSaveProj = async () => {
        try {
          await api.saveProjectStyle(activeProjectId, toAssStyleConfig(next))
          setStyleSaveStatus('saved')
          qc.invalidateQueries({ queryKey: ['projects'] })
          qc.invalidateQueries({ queryKey: ['subtitles', activeProjectId] })
        } catch (err) {
          setStyleSaveStatus('error')
          setErrorNotice((err as Error).message)
        }
      }
      if (immediate) await doSaveProj()
      else styleSaveTimerRef.current = window.setTimeout(doSaveProj, 350)
    },
    [activeProjectId, qc, styleScope, selectedSegment, segmentEditorStyleInfo]
  )

  const handleResetSegmentOverride = useCallback(async (segId: string) => {
    setStyleSaveStatus('saving')
    try {
      const updated = await api.updateSegment(segId, { style_override: null })
      setSegments((prev) => prev.map((s) => (s.id === segId ? updated : s)))
      setStyleSaveStatus('saved')
      setSuccessNotice('Đã xóa tùy chỉnh riêng của câu, dùng lại style chung.')
    } catch (err) {
      setStyleSaveStatus('error')
      setErrorNotice((err as Error).message)
    }
  }, [])

  const handleResetStyle = useCallback(async () => {
    const resetVal: SubtitleStyleConfig = {
      ...fromAssStyleConfig(appSettings?.ass_style || null, DEFAULT_SUBTITLE_STYLE),
      posX: null,
      posY: null,
    }
    setProjectStyle(resetVal)
    if (!activeProjectId) return
    setStyleSaveStatus('saving')
    try {
      await api.saveProjectStyle(activeProjectId, toAssStyleConfig(resetVal))
      setStyleSaveStatus('saved')
      setSuccessNotice('Đã khôi phục style phụ đề về mặc định.')
      qc.invalidateQueries({ queryKey: ['projects'] })
    } catch (err) {
      setStyleSaveStatus('error')
      setErrorNotice((err as Error).message)
    }
  }, [activeProjectId, appSettings?.ass_style, qc])

  const persistSegmentUpdate = useCallback(
    async (segId: string, patch: Partial<SubtitleSegment>) => {
      setSaveState('saving')
      try {
        const updated = await api.updateSegment(segId, patch)
        preserveListScroll(() => {
          setSegments((prev) => prev.map((s) => (s.id === segId ? updated : s)))
        })
        setSaveState('saved')
        setErrorNotice(null)
        refetchHistory()
      } catch (err) {
        setErrorNotice((err as Error).message)
        setSaveState('dirty')
      }
    },
    [preserveListScroll, refetchHistory]
  )

  const handleFieldEdit = (segId: string, field: 'original_text' | 'translated_text' | 'speaker_id', value: string) => {
    setSegments((prev) =>
      prev.map((s) => (s.id === segId ? { ...s, [field]: value, review_status: 'edited' } : s))
    )
    setSaveState('dirty')
    pendingPatchesRef.current[segId] = { ...(pendingPatchesRef.current[segId] || {}), [field]: value }
    if (saveTimersRef.current[segId]) {
      window.clearTimeout(saveTimersRef.current[segId])
    }
    saveTimersRef.current[segId] = window.setTimeout(() => {
      const patch = pendingPatchesRef.current[segId] || { [field]: value }
      delete pendingPatchesRef.current[segId]
      persistSegmentUpdate(segId, patch)
    }, 600)
  }

  const handleManualSaveAll = useCallback(async () => {
    const entries = Object.entries(pendingPatchesRef.current)
    if (entries.length === 0) {
      if (styleSaveTimerRef.current && activeProjectId) {
        window.clearTimeout(styleSaveTimerRef.current)
        styleSaveTimerRef.current = null
        await api.saveProjectStyle(activeProjectId, toAssStyleConfig(projectStyle))
        setStyleSaveStatus('saved')
      }
      setSaveState('saved')
      setSuccessNotice('Tất cả thay đổi phụ đề đã được lưu.')
      return
    }
    for (const [segId, patch] of entries) {
      if (saveTimersRef.current[segId]) {
        window.clearTimeout(saveTimersRef.current[segId])
        delete saveTimersRef.current[segId]
      }
      delete pendingPatchesRef.current[segId]
      await persistSegmentUpdate(segId, patch)
    }
    setSuccessNotice('Đã lưu thay đổi phụ đề.')
  }, [activeProjectId, persistSegmentUpdate, projectStyle])

  const commitTimeEdits = async (seg: SubtitleSegment) => {
    const parsedStart = parseTimecode(draftStart)
    const parsedEnd = parseTimecode(draftEnd)
    if (parsedStart === null || parsedEnd === null || parsedEnd <= parsedStart) {
      setErrorNotice('Timestamp không hợp lệ: thời gian kết thúc phải lớn hơn thời gian bắt đầu.')
      setDraftStart(formatTimecode(seg.start_seconds))
      setDraftEnd(formatTimecode(seg.end_seconds))
      return
    }
    await persistSegmentUpdate(seg.id, { start_seconds: parsedStart, end_seconds: parsedEnd })
  }

  const handleUndo = useCallback(async () => {
    if (!activeProjectId || !canUndo) return
    try {
      const res = await api.undoHistory(activeProjectId)
      preserveListScroll(() => setSegments(res.segments))
      refetchHistory()
      setErrorNotice(null)
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
  }, [activeProjectId, canUndo, preserveListScroll, refetchHistory])

  const handleRedo = useCallback(async () => {
    if (!activeProjectId || !canRedo) return
    try {
      const res = await api.redoHistory(activeProjectId)
      preserveListScroll(() => setSegments(res.segments))
      refetchHistory()
      setErrorNotice(null)
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
  }, [activeProjectId, canRedo, preserveListScroll, refetchHistory])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!shortcutConfig.enabled) return
      const b = shortcutConfig.bindings
      const typing = isTypingInTextField(e.target)

      // Save shortcut saves pending changes cleanly without triggering browser Save Page
      if (matchesShortcut(e, b.save)) {
        e.preventDefault()
        handleManualSaveAll()
        return
      }

      // Never override native browser text editing shortcuts inside inputs/textareas
      if (typing) return

      if (matchesShortcut(e, b.undo)) {
        e.preventDefault()
        handleUndo()
        return
      }
      if (matchesShortcut(e, b.redo)) {
        e.preventDefault()
        handleRedo()
        return
      }

      if (exportOpen) return
      const targetVid = videoRef.current
      if (!targetVid) return

      if (matchesShortcut(e, b.play_pause)) {
        e.preventDefault()
        setReplayUntilSeconds(null)
        if (targetVid.paused) targetVid.play().catch(() => {})
        else targetVid.pause()
      } else if (matchesShortcut(e, b.seek_back_1s)) {
        e.preventDefault()
        const t = Math.max(0, targetVid.currentTime - 1)
        targetVid.currentTime = t
        setCurrentTime(t)
      } else if (matchesShortcut(e, b.seek_forward_1s)) {
        e.preventDefault()
        const t = Math.min(effectiveDuration, targetVid.currentTime + 1)
        targetVid.currentTime = t
        setCurrentTime(t)
      } else if (matchesShortcut(e, b.seek_back_5s)) {
        e.preventDefault()
        const t = Math.max(0, targetVid.currentTime - 5)
        targetVid.currentTime = t
        setCurrentTime(t)
      } else if (matchesShortcut(e, b.seek_forward_5s)) {
        e.preventDefault()
        const t = Math.min(effectiveDuration, targetVid.currentTime + 5)
        targetVid.currentTime = t
        setCurrentTime(t)
      } else if (matchesShortcut(e, b.volume_up)) {
        e.preventDefault()
        const nextVol = Math.min(1, Math.round((targetVid.volume + 0.1) * 100) / 100)
        targetVid.volume = nextVol
        setVolumePct(Math.round(nextVol * 100))
      } else if (matchesShortcut(e, b.volume_down)) {
        e.preventDefault()
        const nextVol = Math.max(0, Math.round((targetVid.volume - 0.1) * 100) / 100)
        targetVid.volume = nextVol
        setVolumePct(Math.round(nextVol * 100))
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [
    shortcutConfig,
    handleManualSaveAll,
    handleUndo,
    handleRedo,
    exportOpen,
    effectiveDuration,
  ])

  const handleAddSubtitle = async () => {
    if (!activeProjectId) return
    const start = Math.round(currentTime * 1000) / 1000
    const end = Math.round((start + 2.0) * 1000) / 1000
    try {
      const created = await api.addSegment(activeProjectId, {
        start_seconds: start,
        end_seconds: end,
        original_text: '',
        translated_text: 'Phụ đề mới',
      })
      await qc.invalidateQueries({ queryKey: ['subtitles', activeProjectId] })
      setSelectedId(created.id)
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
  }

  const handleDeleteSegment = async (segId: string) => {
    try {
      await api.deleteSegment(segId)
      await qc.invalidateQueries({ queryKey: ['subtitles', activeProjectId] })
      refetchHistory()
      if (dubMixedAvailable && dubbedSubSegIds.has(segId)) {
        setDubRemixNeeded(true)
      }
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
  }

  const handleRemixDubbing = async () => {
    if (!activeProjectId || dubRemixPending) return
    setDubRemixPending(true)
    setErrorNotice(null)
    try {
      await api.mixProjectDubbing(activeProjectId)
      setDubRemixNeeded(false)
      setSuccessNotice('Đã bắt đầu trộn lại bản lồng tiếng theo phụ đề mới (không cần tạo lại TTS).')
      qc.invalidateQueries({ queryKey: ['dubbing-summary', activeProjectId] })
    } catch (err) {
      setErrorNotice((err as Error).message)
    } finally {
      setDubRemixPending(false)
    }
  }

  const handleSplitSegment = async (seg: SubtitleSegment) => {
    const splitTime =
      currentTime > seg.start_seconds + 0.15 && currentTime < seg.end_seconds - 0.15
        ? currentTime
        : (seg.start_seconds + seg.end_seconds) / 2
    try {
      const res = await api.splitSegment(seg.id, { split_time_seconds: splitTime })
      preserveListScroll(() => setSegments(res.segments))
      refetchHistory()
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
  }

  const handleMergeWithNext = async (seg: SubtitleSegment) => {
    const idx = segments.findIndex((s) => s.id === seg.id)
    if (idx === -1 || idx >= segments.length - 1) return
    const nextSeg = segments[idx + 1]
    try {
      const res = await api.mergeSegment(seg.id, nextSeg.id)
      preserveListScroll(() => setSegments(res.segments))
      refetchHistory()
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
  }

  const handleSearchReplaceAll = async () => {
    if (!activeProjectId || !searchQuery.trim()) return
    try {
      const res = await api.bulkSubtitles(activeProjectId, {
        action: 'search_replace',
        search_text: searchQuery,
        replace_text: replaceQuery,
        field_target: replaceTarget,
        segment_ids: [],
      })
      preserveListScroll(() => setSegments(res.segments))
      refetchHistory()
      setSuccessNotice('Đã thay thế hàng loạt thành công.')
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
  }

  const handleClearAllVietnamese = async () => {
    if (!activeProjectId || segments.length === 0) return
    if (
      !window.confirm(
        'Xóa toàn bộ nội dung Tiếng Việt ở cột bên phải? (Vẫn giữ nguyên văn bản gốc, timestamp và có thể Hoàn tác bằng Undo).'
      )
    ) {
      return
    }
    try {
      const res = await api.bulkSubtitles(activeProjectId, { action: 'clear_translations' })
      preserveListScroll(() => setSegments(res.segments))
      refetchHistory()
      setSuccessNotice('Đã xóa toàn bộ phụ đề Tiếng Việt (có thể bấm Hoàn tác để khôi phục).')
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
  }

  useEffect(() => {
    if (!activeProjectId || segments.length === 0) return
    const trackKey = `${activeProjectId}:${subData?.active_track?.id || 'default'}`
    if (autoExtendedCpsKeyRef.current === trackKey) return
    const hasHighCps = segments.some((seg) => {
      const txt = (seg.translated_text || seg.original_text || '').trim()
      if (!txt) return false
      const m = computeTextMetrics(txt, seg.start_seconds, seg.end_seconds)
      return m.cps > targetCpsMax
    })
    autoExtendedCpsKeyRef.current = trackKey
    if (!hasHighCps) return
    let cancelled = false
    api
      .extendCpsTiming(activeProjectId)
      .then((res) => {
        if (!cancelled && res.updated_count > 0) {
          preserveListScroll(() => setSegments(res.segments))
        }
      })
      .catch(() => {
        // silent background optimization
      })
    return () => {
      cancelled = true
    }
  }, [activeProjectId, subData?.active_track?.id, segments, targetCpsMax])

  const handleDeleteAllSegments = async () => {
    if (!activeProjectId || segments.length === 0) return
    if (
      !window.confirm(
        `Xóa toàn bộ ${segments.length} câu phụ đề của track hiện tại? (Có thể bấm Hoàn tác / Ctrl+Z để khôi phục).`
      )
    ) {
      return
    }
    try {
      const res = await api.bulkSubtitles(activeProjectId, { action: 'delete_all' })
      setSegments(res.segments)
      setSelectedId('')
      refetchHistory()
      setSuccessNotice('Đã xóa tất cả câu phụ đề (có thể bấm Hoàn tác để khôi phục).')
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
  }

  const handleShiftTimeBulk = async () => {
    if (!activeProjectId) return
    const delta = Number(shiftSeconds)
    if (!Number.isFinite(delta) || delta === 0) return
    try {
      const res = await api.bulkSubtitles(activeProjectId, {
        action: 'shift_time',
        shift_seconds: delta,
        segment_ids: [],
      })
      preserveListScroll(() => setSegments(res.segments))
      refetchHistory()
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
  }

  const handleJumpPrevNext = (dir: -1 | 1) => {
    if (segments.length === 0) return
    const idx = segments.findIndex((s) => s.id === selectedId)
    const nextIdx = idx === -1 ? 0 : Math.max(0, Math.min(segments.length - 1, idx + dir))
    selectAndJump(segments[nextIdx], true)
  }

  const handleImportExternalSubtitle = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file || !activeProjectId) return
    try {
      const res = await api.importSubtitleFile(activeProjectId, file)
      await qc.invalidateQueries({ queryKey: ['subtitles', activeProjectId] })
      if (res.detected_mode === 'merged_translation') {
        setSuccessNotice(`Đã ghép ${res.segment_count} câu bản dịch tiếng Việt vào phụ đề gốc hiện có.`)
      } else if (res.detected_mode === 'bilingual') {
        setSuccessNotice(`Đã nhập ${res.segment_count} câu và tự động tách dòng gốc / tiếng Việt.`)
      } else {
        setSuccessNotice(`Đã nhập ${res.segment_count} câu phụ đề từ file ${file.name}.`)
      }
    } catch (err) {
      setErrorNotice((err as Error).message)
    }
    e.target.value = ''
  }

  const cardActionsRef = useRef<SegmentCardActions>(null!)
  cardActionsRef.current = {
    registerRef: (id, el) => {
      segmentCardRefs.current[id] = el
    },
    selectAndJump,
    setDraftStart,
    setDraftEnd,
    commitTimeEdits,
    openRetranslate: async (seg) => {
      await handleManualSaveAll()
      setRetranslateConfig({ scope: 'selected', segs: [seg] })
      setRetranslateOpen(true)
    },
    toggleHistory: (id) => setOpenSegHistoryId((prev) => (prev === id ? null : id)),
    splitSegment: handleSplitSegment,
    mergeWithNext: handleMergeWithNext,
    deleteSegment: handleDeleteSegment,
    fieldEdit: handleFieldEdit,
    focusTranslation: (id, currentVal) => {
      if (!(id in initialTransRef.current)) {
        initialTransRef.current[id] = currentVal
      }
    },
    restoreTranslation: (id) => {
      const origVal = initialTransRef.current[id]
      if (origVal !== undefined) handleFieldEdit(id, 'translated_text', origVal)
    },
    assignSpeaker: async (subtitleSegId, speakerUuid) => {
      if (!activeProjectId) return
      try {
        await api.assignSegmentSpeaker(activeProjectId, subtitleSegId, speakerUuid)
        await Promise.all([refetchSpeakers(), refetchFullDubEditor()])
      } catch (err) {
        setErrorNotice((err as Error).message)
      }
    },
    overrideVoice: async (subtitleSegId, voiceId) => {
      if (!activeProjectId) return
      try {
        await api.overrideSegmentVoice(activeProjectId, subtitleSegId, voiceId)
        await Promise.all([refetchSpeakers(), refetchFullDubEditor()])
      } catch (err) {
        setErrorNotice((err as Error).message)
      }
    },
    playOrigSample: (seg) => {
      if (!activeProjectId || !origSampleAudioRef.current) return
      const s = seg.start_seconds.toFixed(2)
      const e = Math.max(seg.start_seconds + 0.6, seg.end_seconds).toFixed(2)
      origSampleAudioRef.current.src = `/api/projects/${activeProjectId}/speakers/audio-sample?start_s=${s}&end_s=${e}`
      origSampleAudioRef.current.play().catch(() => undefined)
    },
  }

  const videoUrl = activeProject?.media ? `/api/projects/${activeProject.id}/video` : null

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#0B0C10]">
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#232734] bg-[#0E1016] px-5 py-3">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-base font-semibold text-white">Trình chỉnh sửa &amp; Style phụ đề</h1>
          <Select
            className="w-56"
            value={activeProjectId}
            onChange={(e) => navigate(`/editor/${e.target.value}`)}
          >
            {projects.length === 0 && <option value="">Chưa có dự án nào</option>}
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} ({p.segment_count} câu)
              </option>
            ))}
          </Select>
          {(subData?.tracks?.length ?? 0) > 0 && (
            <Select
              className="w-60"
              aria-label="Chọn phụ đề"
              title="Chọn track phụ đề đang chỉnh sửa"
              value={subData?.active_track?.id || ''}
              onChange={async (e) => {
                const nextTrackId = e.target.value
                if (!activeProjectId || !nextTrackId || nextTrackId === subData?.active_track?.id) return
                try {
                  await handleManualSaveAll()
                  await api.activateTrack(activeProjectId, nextTrackId)
                  await Promise.all([
                    qc.invalidateQueries({ queryKey: ['subtitles', activeProjectId] }),
                    qc.invalidateQueries({ queryKey: ['dubbing-summary', activeProjectId] }),
                    qc.invalidateQueries({ queryKey: ['dubbing-project', activeProjectId] }),
                    qc.invalidateQueries({ queryKey: ['projects'] }),
                  ])
                  setSuccessNotice('Đã chuyển sang bản phụ đề đã chọn.')
                } catch (err) {
                  setErrorNotice((err as Error).message)
                }
              }}
            >
              {(subData?.tracks || []).map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name} ({t.language})
                </option>
              ))}
            </Select>
          )}
          <Badge tone={saveState === 'saved' ? 'success' : saveState === 'saving' ? 'accent' : 'warning'}>
            {saveState === 'saved' ? (
              <>
                <Check className="h-3 w-3" /> Đã lưu
              </>
            ) : saveState === 'saving' ? (
              'Đang lưu...'
            ) : (
              'Chưa lưu'
            )}
          </Badge>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={handleManualSaveAll}
            disabled={!activeProjectId}
            title={`Lưu thay đổi phụ đề (${shortcutConfig.bindings.save})`}
          >
            <Save className="h-3.5 w-3.5" /> Lưu
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={handleUndo}
            disabled={!canUndo}
            title={`Hoàn tác (${shortcutConfig.bindings.undo})`}
          >
            <Undo2 className="h-3.5 w-3.5" /> Undo
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={handleRedo}
            disabled={!canRedo}
            title={`Làm lại (${shortcutConfig.bindings.redo})`}
          >
            <Redo2 className="h-3.5 w-3.5" /> Redo
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setShowBulkBar((v) => !v)}>
            <Replace className="h-3.5 w-3.5" /> Tìm / Sửa hàng loạt
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={!activeProjectId || segments.length === 0}
            onClick={async () => {
              await handleManualSaveAll()
              setRetranslateConfig({ scope: 'all', segs: selectedSegment ? [selectedSegment] : [] })
              setRetranslateOpen(true)
            }}
            title="Đổi model AI và dịch lại phụ đề (không cần quét lại OCR/âm thanh)"
          >
            <Sparkles className="h-3.5 w-3.5 text-[#7BA0FF]" /> Dịch lại (Đổi Model)
          </Button>
          <label className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-lg border border-[#2A3040] bg-[#1A1E29] px-3 text-xs font-medium text-slate-200 hover:bg-[#232836]">
            <Upload className="h-3.5 w-3.5" /> Nhập SRT/VTT/ASS
            <input type="file" accept=".srt,.vtt,.ass,.ssa" className="hidden" onChange={handleImportExternalSubtitle} />
          </label>
          <Button
            size="sm"
            disabled={segments.length === 0}
            onClick={async () => {
              await handleManualSaveAll()
              setExportOpen(true)
            }}
          >
            <Download className="h-3.5 w-3.5" /> Xem trước &amp; Xuất Phụ đề / Video
          </Button>
        </div>
      </div>

      {errorNotice && (
        <div className="flex items-center justify-between border-b border-rose-500/30 bg-rose-500/10 px-5 py-2 text-xs text-rose-200">
          <span>{errorNotice}</span>
          <button type="button" onClick={() => setErrorNotice(null)} className="underline">Đóng</button>
        </div>
      )}
      {successNotice && (
        <div className="flex items-center justify-between border-b border-emerald-500/30 bg-emerald-500/10 px-5 py-1.5 text-xs text-emerald-200">
          <span>{successNotice}</span>
          <button type="button" onClick={() => setSuccessNotice(null)} className="underline">Đóng</button>
        </div>
      )}
      {dubRemixNeeded && dubMixedAvailable && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-500/30 bg-amber-500/10 px-5 py-2 text-xs text-amber-200">
          <span>Bạn vừa xóa câu phụ đề — bản lồng tiếng hiện tại vẫn còn giọng của câu đã xóa.</span>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              disabled={dubRemixPending}
              onClick={handleRemixDubbing}
            >
              {dubRemixPending ? 'Đang gửi...' : 'Trộn lại ngay'}
            </Button>
            <button type="button" onClick={() => setDubRemixNeeded(false)} className="underline text-amber-300">
              Để sau
            </button>
          </div>
        </div>
      )}

      {showBulkBar && (
        <div className="flex flex-wrap items-end gap-3 border-b border-[#232734] bg-[#12141B] px-5 py-3 text-xs">
          <div className="w-44">
            <Label>Tìm kiếm</Label>
            <Input placeholder="Từ cần tìm..." value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)} />
          </div>
          <div className="w-44">
            <Label>Thay thế bằng</Label>
            <Input placeholder="Thay bằng..." value={replaceQuery} onChange={(e) => setReplaceQuery(e.target.value)} />
          </div>
          <div className="w-40">
            <Label>Phạm vi</Label>
            <Select value={replaceTarget} onChange={(e) => setReplaceTarget(e.target.value as any)}>
              <option value="translated_text">Bản tiếng Việt</option>
              <option value="original_text">Bản gốc</option>
              <option value="both">Cả hai</option>
            </Select>
          </div>
          <Button size="sm" variant="secondary" onClick={handleSearchReplaceAll}>
            Thay thế tất cả
          </Button>
          <div className="mx-2 h-7 w-px bg-[#232734]" />
          <div className="w-28">
            <Label>Dịch thời gian (s)</Label>
            <Input type="number" step="0.1" value={shiftSeconds} onChange={(e) => setShiftSeconds(e.target.value)} />
          </div>
          <Button size="sm" variant="outline" onClick={handleShiftTimeBulk}>
            <Clock className="h-3.5 w-3.5" /> Dịch giờ tất cả
          </Button>
        </div>
      )}

      {/* Single Unified Sub-Navbar across Editor */}
      {!videoExpanded && (
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#232734] bg-[#0E1016] px-4 py-1.5 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <Button
              size="sm"
              variant={rightPanel === 'subtitles' && !sidebarCollapsed ? 'primary' : 'outline'}
              onClick={() => {
                setRightPanel('subtitles')
                setSidebarCollapsed(false)
              }}
              title="Hiển thị danh sách phụ đề ở cột phải"
            >
              <ListChecks className="h-3.5 w-3.5" />
              Phụ đề ({segments.length})
            </Button>
            <Button
              size="sm"
              variant={rightPanel === 'style' && !sidebarCollapsed ? 'primary' : 'outline'}
              onClick={() => toggleRightPanel('style')}
              title="Mở bảng tùy chỉnh giao diện phụ đề ở cột phải"
            >
              <Palette className="h-3.5 w-3.5" />
              Giao diện ({segmentEditorStyleInfo.style.fontName} · {segmentEditorStyleInfo.style.fontSize}px)
            </Button>
            <Button
              size="sm"
              variant={positionEditMode ? 'primary' : 'outline'}
              onClick={() => setPositionEditMode((v) => !v)}
              disabled={!videoUrl}
              title="Bật chế độ kéo thả phụ đề trực tiếp trên khung hình video"
            >
              <Move className="h-3.5 w-3.5" />
              {positionEditMode ? 'Đang kéo vị trí' : 'Kéo vị trí'}
            </Button>
            {(projectStyle.posX != null || projectStyle.posY != null) && (
              <Button
                size="sm"
                variant="ghost"
                onClick={() =>
                  handleStyleChange({
                    ...projectStyle,
                    posX: null,
                    posY: null,
                    verticalPos: 'bottom',
                    horizontalAlign: 'center',
                    marginV: 28,
                    marginH: 20,
                  })
                }
                title="Khôi phục vị trí phụ đề mặc định"
              >
                <RotateCcw className="h-3.5 w-3.5" /> Reset Position
              </Button>
            )}
            {projectStyle.posX != null && projectStyle.posY != null && (
              <span className="text-[11px] text-amber-300">
                Vị trí: X {Math.round(projectStyle.posX * 100)}% · Y {Math.round(projectStyle.posY * 100)}%
              </span>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <Button
              size="sm"
              variant="outline"
              onClick={() => setVideoExpanded(true)}
              title="Mở rộng Video Preview tối đa"
            >
              <Maximize2 className="h-3.5 w-3.5" /> Mở rộng Video
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={() => setSidebarCollapsed((v) => !v)}
              title={sidebarCollapsed ? 'Mở cột phải' : 'Thu gọn cột phải để xem Video rộng hơn'}
            >
              {sidebarCollapsed ? <PanelRightOpen className="h-3.5 w-3.5" /> : <PanelRightClose className="h-3.5 w-3.5" />}
              {sidebarCollapsed ? 'Mở cột phải' : 'Thu gọn sidebar'}
            </Button>
            {!sidebarCollapsed && (
              <button
                type="button"
                onClick={() => setShowHistoryDrawer((v) => !v)}
                className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition-colors ${
                  showHistoryDrawer
                    ? 'border-[#315EFB] bg-[#315EFB]/15 text-white'
                    : 'border-[#232734] bg-[#12141B] text-slate-300 hover:text-white'
                }`}
              >
                <History className="h-3.5 w-3.5" />
                Lịch sử ({changeHistory.length})
                {showHistoryDrawer ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
              </button>
            )}
          </div>
        </div>
      )}

      {/* Main Split View: Left Full-Width Live Video | Right Spacious Panel (Subtitles / Style) */}
      <div className="relative grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-12">
        {/* Left Column (expands to 12 cols when sidebar collapsed or fixed full-viewport when expanded) */}
        <div
          className={
            videoExpanded
              ? 'fixed inset-0 z-50 flex flex-col overflow-hidden bg-[#090A0E] p-4 space-y-3'
              : `flex min-h-0 flex-col overflow-y-auto border-b border-[#232734] bg-[#090A0E] p-3 space-y-2.5 ${
                  sidebarCollapsed ? 'lg:col-span-12 border-b-0' : 'lg:col-span-6 lg:border-b-0 lg:border-r'
                }`
          }
        >
          {videoExpanded && (
            <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 rounded-lg border border-[#232734] bg-[#0E1016] px-3 py-1.5 text-xs">
              <div className="flex flex-wrap items-center gap-1.5">
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => {
                    setVideoExpanded(false)
                    setRightPanel('style')
                    setSidebarCollapsed(false)
                  }}
                >
                  <Palette className="h-3.5 w-3.5" />
                  Tùy chỉnh giao diện
                </Button>
                <Button
                  size="sm"
                  variant={positionEditMode ? 'primary' : 'outline'}
                  onClick={() => setPositionEditMode((v) => !v)}
                  disabled={!videoUrl}
                >
                  <Move className="h-3.5 w-3.5" />
                  {positionEditMode ? 'Đang kéo vị trí' : 'Kéo vị trí'}
                </Button>
              </div>
              <Button size="sm" variant="primary" onClick={() => setVideoExpanded(false)}>
                <Minimize2 className="h-3.5 w-3.5" /> Thu nhỏ (Esc)
              </Button>
            </div>
          )}

          <VideoSubtitlePreview
            videoRef={videoRef}
            videoUrl={videoUrl}
            segments={segments}
            muted={isMuted}
            onToggleMute={() => setIsMuted((v) => !v)}
            selectedSegment={selectedSegment}
            currentTime={currentTime}
            onTimeUpdate={setCurrentTime}
            onDurationChange={setDuration}
            onPlayStateChange={setIsPlaying}
            displayMode={overlayMode}
            styleConfig={projectStyle}
            replayUntilSeconds={replayUntilSeconds}
            onReplayWindowFinished={() => setReplayUntilSeconds(null)}
            maxHeightClass={videoExpanded ? 'max-h-[68vh]' : sidebarCollapsed ? 'max-h-[560px]' : 'max-h-[430px]'}
            positionEditMode={positionEditMode}
            fallbackOcrBbox={tightFallbackOcrBbox}
            onPositionChange={(posX, posY, draggedCue) => {
              if (styleScope === 'segment' && (draggedCue || selectedSegment)) {
                const targetSeg = draggedCue || selectedSegment
                if (targetSeg) {
                  const base = targetSeg.style_override
                    ? fromAssStyleConfig(targetSeg.style_override, projectStyle)
                    : projectStyle
                  const nextSegStyle = { ...base, preset: 'custom' as const, posX, posY }
                  const assOverride = toAssStyleConfig(nextSegStyle)
                  setSegments((prev) =>
                    prev.map((s) => (s.id === targetSeg.id ? { ...s, style_override: assOverride } : s))
                  )
                  void api.updateSegment(targetSeg.id, { style_override: assOverride })
                  setSuccessNotice(`Đã lưu vị trí riêng cho câu #${targetSeg.segment_index}.`)
                  return
                }
              }
              void handleStyleChange(
                {
                  ...projectStyle,
                  preset: 'custom',
                  posX,
                  posY,
                },
                true
              )
              setSuccessNotice(`Đã lưu vị trí phụ đề mới (${Math.round(posX * 100)}%, ${Math.round(posY * 100)}%).`)
            }}
          />

          {/* Video Playback, Context Replay & Display Mode Controls */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#232734] bg-[#0E1016] px-3 py-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-1.5">
              {selectedSegment && (
                <Button
                  size="sm"
                  disabled={!videoUrl}
                  onClick={() => playSelectedWithContext(selectedSegment)}
                  title="Nghe âm thanh gốc + phụ đề xung quanh câu đang chọn"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Phát lại câu #{selectedSegment.segment_index} (±{contextPadSeconds}s)
                </Button>
              )}
              <Select
                className="h-8 w-20 text-[11px]"
                value={contextPadSeconds}
                onChange={(e) => setContextPadSeconds(Number(e.target.value))}
                title="Khoảng thời gian ngữ cảnh trước & sau câu"
              >
                <option value={1}>±1s</option>
                <option value={2}>±2s</option>
                <option value={3}>±3s</option>
                <option value={5}>±5s</option>
              </Select>
              <Button size="sm" variant="outline" onClick={() => handleJumpPrevNext(-1)} disabled={segments.length === 0}>
                <ChevronLeft className="h-3.5 w-3.5" /> Câu trước
              </Button>
              <Button size="sm" variant="outline" onClick={() => handleJumpPrevNext(1)} disabled={segments.length === 0}>
                Câu sau <ChevronRight className="h-3.5 w-3.5" />
              </Button>
              {dubMixedAvailable && (
                <>
                  <Button
                    size="sm"
                    variant={dubDemoActive ? 'primary' : 'outline'}
                    onClick={() => setDubDemoActive((v) => !v)}
                    title="Phát bản lồng tiếng Local TTS thay cho âm thanh gốc của video"
                  >
                    <Volume2 className="h-3.5 w-3.5" />
                    {dubDemoActive
                      ? `Đang phát: ${effectiveDubPreviewMode === 'multi_speaker' ? 'Đa giọng' : '1 giọng'}`
                      : `Nghe lồng tiếng${hasSingleDub && hasMultiDub ? '' : hasMultiDub ? ' (Đa giọng)' : ' (1 giọng)'}`}
                  </Button>
                  {hasSingleDub && hasMultiDub && (
                    <Select
                      className="h-8 w-32 text-[11px]"
                      value={effectiveDubPreviewMode}
                      onChange={(e) => {
                        setDubPreviewMode(e.target.value as 'single_voice' | 'multi_speaker')
                        setDubAudioBust(Date.now())
                      }}
                      title="Chọn bản lồng tiếng để nghe thử"
                    >
                      <option value="single_voice">1 giọng</option>
                      <option value="multi_speaker">Đa giọng</option>
                    </Select>
                  )}
                  {dubSourceMode === 'original_ducking' && (
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={remuxingTtsOnly}
                      title="Bản trộn hiện đang giữ giọng gốc — bấm để tách giọng gốc, chỉ giữ nhạc nền/SFX và giọng Việt"
                      onClick={async () => {
                        if (!activeProjectId) return
                        setRemuxingTtsOnly(true)
                        try {
                          const fullDub = await api.getProjectDubbing(activeProjectId)
                          const prevMix = fullDub?.dubbing_project?.mix_settings || {}
                          await api.updateProjectDubbingSettings(activeProjectId, {
                            mix_settings: { ...prevMix, source_mode: 'vocal_removed_bg' },
                          })
                          await api.mixProjectDubbing(activeProjectId)
                          setTimeout(async () => {
                            await Promise.all([
                              qc.invalidateQueries({ queryKey: ['dubbing-summary', activeProjectId] }),
                              qc.invalidateQueries({ queryKey: ['dubbing-project', activeProjectId] }),
                            ])
                            setDubAudioBust(Date.now())
                            setRemuxingTtsOnly(false)
                            setSuccessNotice('Đã trộn lại: tách giọng gốc, chỉ giữ nhạc nền/SFX và giọng lồng tiếng.')
                          }, 1800)
                        } catch (err) {
                          setRemuxingTtsOnly(false)
                          setErrorNotice((err as Error).message)
                        }
                      }}
                    >
                      {remuxingTtsOnly ? 'Đang tách giọng gốc...' : 'Tách giọng gốc'}
                    </Button>
                  )}
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={!activeProjectId || segments.length === 0}
                    onClick={() => navigate(`/dubbing/${activeProjectId}`)}
                    title="Mở trang chỉnh Lồng tiếng Local TTS cho dự án này"
                  >
                    <Mic className="h-3.5 w-3.5 text-[#7BA0FF]" /> Chỉnh lồng tiếng
                  </Button>
                </>
              )}
              {dubMixedAvailable && activeProjectId && (
                <audio
                  ref={dubAudioRef}
                  src={`/api/projects/${activeProjectId}/dubbing/mixed-audio?mode=${effectiveDubPreviewMode}&v=${dubAudioBust}`}
                  preload="auto"
                  className="hidden"
                />
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-slate-300">
                {formatTimecode(currentTime)} / {formatTimecode(effectiveDuration)}
              </span>
              <Select
                className="h-8 w-36 text-xs"
                value={overlayMode}
                onChange={(e) => setOverlayMode(e.target.value as DisplayContentMode)}
              >
                <option value="bilingual">Hiển thị: Song ngữ</option>
                <option value="vietnamese">Hiển thị: Tiếng Việt</option>
                <option value="original">Hiển thị: Bản gốc</option>
                <option value="off">Tắt phụ đề</option>
              </Select>
              {overlayMode === 'bilingual' && (
                <Select
                  className="h-8 w-40 text-xs"
                  value={projectStyle.bilingualOrder}
                  onChange={(e) =>
                    handleStyleChange({
                      ...projectStyle,
                      bilingualOrder: e.target.value as BilingualOrder,
                    })
                  }
                >
                  <option value="translated_first">Dịch trên · Gốc dưới</option>
                  <option value="original_first">Gốc trên · Dịch dưới</option>
                </Select>
              )}
            </div>
          </div>

          {/* Interactive Timeline Bar */}
          <div className="rounded-xl border border-[#232734] bg-[#0E1016] px-3 py-2.5">
            <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-400">
              <span>Timeline ({segments.length} câu) — click vào bar để tua hoặc chọn câu</span>
              <div className="flex items-center gap-1.5">
                {[1, 2, 4].map((z) => (
                  <button
                    key={z}
                    type="button"
                    onClick={() => setTimelineZoom(z)}
                    className={`rounded px-2 py-0.5 ${
                      timelineZoom === z ? 'bg-[#315EFB] text-white' : 'bg-[#171A23] text-slate-400 hover:text-white'
                    }`}
                  >
                    {z}x
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto pb-1">
              <div
                onClick={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect()
                  const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width))
                  const t = ratio * effectiveDuration
                  seekTo(t, false)
                  const hit =
                    segments.find((s) => t >= s.start_seconds - 0.05 && t <= s.end_seconds) ||
                    segments.find((s) => s.start_seconds >= t)
                  if (hit) {
                    setSelectedId(hit.id)
                    requestAnimationFrame(() => scrollSegmentIntoView(hit.id))
                  }
                }}
                className="relative h-12 cursor-pointer rounded-lg border border-[#232734] bg-[#0B0C10]"
                style={{ width: `${timelineZoom * 100}%`, minWidth: '100%' }}
              >
                {segments.map((seg) => {
                  const leftPct = (seg.start_seconds / effectiveDuration) * 100
                  const widthPct = Math.max(0.4, ((seg.end_seconds - seg.start_seconds) / effectiveDuration) * 100)
                  const active = seg.id === selectedId
                  return (
                    <div
                      key={seg.id}
                      onClick={(e) => {
                        e.stopPropagation()
                        selectAndJump(seg, true)
                      }}
                      title={`#${seg.segment_index}: ${seg.translated_text || seg.original_text}`}
                      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                      className={`absolute top-1.5 bottom-1.5 truncate rounded px-1.5 py-0.5 text-[10px] leading-tight transition-colors ${
                        active
                          ? 'z-10 border border-white/70 bg-[#315EFB] text-white'
                          : 'border border-[#315EFB]/40 bg-[#315EFB]/25 text-slate-200 hover:bg-[#315EFB]/45'
                      }`}
                    >
                      #{seg.segment_index} {seg.translated_text || seg.original_text}
                    </div>
                  )
                })}
                <div
                  className="pointer-events-none absolute top-0 bottom-0 z-20 w-0.5 bg-rose-400"
                  style={{ left: `${Math.min(100, (currentTime / effectiveDuration) * 100)}%` }}
                />
              </div>
            </div>
          </div>
        </div>

        {/* Boundary Collapse/Expand Arrow Handle */}
        {!videoExpanded && !sidebarCollapsed && (
          <button
            type="button"
            onClick={() => setSidebarCollapsed(true)}
            title="Thu gọn thanh phụ đề để mở rộng Video Preview"
            className="hidden lg:flex absolute left-1/2 top-1/2 z-30 -translate-x-1/2 -translate-y-1/2 h-10 w-5 items-center justify-center rounded-full border border-[#2B3347] bg-[#141824] text-slate-300 shadow-md hover:border-[#315EFB] hover:text-white"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        )}

        {/* Right Column: Unified Subtitle & AI Review + Expandable History */}
        <div className={`min-h-0 flex-col lg:col-span-6 ${sidebarCollapsed || videoExpanded ? 'hidden' : 'flex'}`}>

          {showHistoryDrawer && (
            <div className="max-h-52 space-y-1.5 overflow-y-auto border-b border-[#232734] bg-[#0B0C10] px-4 py-2.5 text-xs">
              <div className="flex items-center justify-between text-[11px] font-semibold text-slate-300">
                <span>Lịch sử chỉnh sửa &amp; duyệt gần đây</span>
                <button type="button" onClick={() => setShowHistoryDrawer(false)} className="text-slate-400 hover:text-white">
                  Đóng
                </button>
              </div>
              {changeHistory.length === 0 ? (
                <div className="py-2 text-slate-500">Chưa có lịch sử thay đổi nào được ghi nhận.</div>
              ) : (
                changeHistory.slice(0, 30).map((h) => (
                  <div
                    key={h.id}
                    className={`flex items-center justify-between rounded border border-[#232734] bg-[#12141B] px-3 py-1.5 ${
                      h.is_undone ? 'opacity-50' : ''
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="truncate font-medium text-white">{h.summary}</div>
                      <div className="text-[10px] text-slate-400">
                        {h.action} • {formatRelativeDate(h.created_at)}
                      </div>
                    </div>
                    <Badge tone={h.is_undone ? 'warning' : 'success'}>
                      {h.is_undone ? 'Đã hoàn tác' : 'Đang áp dụng'}
                    </Badge>
                  </div>
                ))
              )}
            </div>
          )}

          {rightPanel === 'style' ? (
            <div className="flex min-h-0 flex-1 flex-col overflow-y-auto p-4">
              <SubtitleStyleEditor
                style={segmentEditorStyleInfo.style}
                onChange={handleStyleChange}
                onReset={handleResetStyle}
                onBack={() => setRightPanel('subtitles')}
                saveStatus={styleSaveStatus}
                selectedSegment={selectedSegment}
                applyScope={styleScope}
                onChangeApplyScope={setStyleScope}
                onResetSegmentOverride={handleResetSegmentOverride}
                autoScaledFromFontSize={segmentEditorStyleInfo.autoScaledFrom}
              />
            </div>
          ) : (
            <div className="flex min-h-0 flex-1 flex-col">
              {/* Compact Search & Filter Toolbar above Subtitle List */}
              <div className="relative z-10 shrink-0 flex items-center justify-between gap-2 border-b border-[#232734] bg-[#12141B] px-3.5 py-2.5 text-xs">
                <div className="flex min-w-0 flex-1 items-center gap-1.5">
                  <div className="relative min-w-[100px] max-w-[160px] flex-1">
                    <Search className="pointer-events-none absolute left-2 top-2 h-3.5 w-3.5 text-slate-500" />
                    <Input
                      className="h-7 w-full pl-7 text-[11px]"
                      placeholder="Tìm câu bất kỳ..."
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                    />
                  </div>
                  <Select
                    className="h-7 w-36 shrink-0 text-[11px]"
                    value={filterMode}
                    onChange={(e) => setFilterMode(e.target.value as any)}
                  >
                    <option value="all">Lọc: Tất cả ({segments.length})</option>
                    <option value="untranslated">Chưa dịch tiếng Việt</option>
                    <option value="too_long">Quá dài / CPS cao</option>
                    <option value="low_confidence">Độ tin cậy thấp</option>
                    <option value="warnings">Có cảnh báo</option>
                  </Select>
                </div>

                <div className="flex shrink-0 items-center gap-1.5">
                  <Button
                    size="sm"
                    variant="outline"
                    className="whitespace-nowrap px-2.5 text-[11px]"
                    onClick={handleClearAllVietnamese}
                    disabled={!activeProjectId || !segments.some((s) => (s.translated_text || '').trim().length > 0)}
                    title="Xóa toàn bộ chữ Tiếng Việt ở cột bên phải (giữ câu gốc & timestamp)"
                  >
                    <Trash2 className="h-3.5 w-3.5 text-amber-300" /> Xóa Tiếng Việt
                  </Button>
                  <Button
                    size="sm"
                    variant="danger"
                    className="whitespace-nowrap px-2.5 text-[11px]"
                    onClick={handleDeleteAllSegments}
                    disabled={!activeProjectId || segments.length === 0}
                    title="Xóa tất cả câu phụ đề (có hỗ trợ Hoàn tác / Undo)"
                  >
                    <Trash2 className="h-3.5 w-3.5" /> Xóa tất cả
                  </Button>
                  <Button
                    size="sm"
                    className="whitespace-nowrap px-2.5 text-[11px]"
                    onClick={handleAddSubtitle}
                    disabled={!activeProjectId}
                  >
                    <Plus className="h-3.5 w-3.5" /> Thêm câu
                  </Button>
                </div>
              </div>

              {/* Scroll-preserved Clickable Segment List */}
              <div ref={listContainerRef} className="flex-1 space-y-2 overflow-y-auto p-3.5">
                {subsLoading && <div className="text-sm text-slate-400">Đang tải danh sách phụ đề...</div>}
                {!subsLoading && filteredSegments.length === 0 && (
                  <div className="rounded-xl border border-[#232734] bg-[#12141B] p-8 text-center text-sm text-slate-400">
                    Không có câu phụ đề nào phù hợp bộ lọc.
                  </div>
                )}

                {filteredSegments.map((seg) => {
                  const isSelected = seg.id === selectedId
                  const isCurrent = activeCueAtPlayhead?.id === seg.id
                  const isHistoryOpen = openSegHistoryId === seg.id
                  const historyItems = isHistoryOpen
                    ? changeHistory.filter((h) => h.summary.includes(`#${seg.segment_index}`))
                    : undefined

                  return (
                    <SubtitleSegmentCard
                      key={seg.id}
                      seg={seg}
                      isSelected={isSelected}
                      isCurrent={isCurrent}
                      isHistoryOpen={isHistoryOpen}
                      draftStart={isSelected ? draftStart : ''}
                      draftEnd={isSelected ? draftEnd : ''}
                      maxLinesLimit={maxLinesLimit}
                      maxCharsLimit={maxCharsLimit}
                      targetCpsMax={targetCpsMax}
                      initialTransValue={initialTransRef.current[seg.id]}
                      historyItems={historyItems}
                      speakerOptions={editorSpeakerOptions}
                      voiceOptions={editorVoiceOptions}
                      dubMeta={dubMetaBySubId.get(seg.id)}
                      actionsRef={cardActionsRef}
                    />
                  )
                })}
              </div>
              <audio ref={origSampleAudioRef} className="hidden" />
            </div>
          )}
        </div>
      </div>

      {/* Merged Preview Before Export + Export Video / Subtitles Modal */}
      <ExportModal
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        project={activeProject}
        segments={segments}
        videoUrl={videoUrl}
        sampleCue={selectedSegment || activeCueAtPlayhead}
        initialTime={currentTime}
        projectStyle={projectStyle}
        onChangeStyle={(next) => handleStyleChange(next, true)}
      />

      {activeProjectId && (
        <RetranslateModal
          open={retranslateOpen}
          onClose={() => setRetranslateOpen(false)}
          projectId={activeProjectId}
          projectName={activeProject?.name}
          currentStyle={activeProject?.translation_style || 'natural'}
          totalSegmentsCount={segments.length}
          initialScope={retranslateConfig.scope}
          selectedSegments={retranslateConfig.segs}
          onCompleted={() => {
            setSuccessNotice('Đã dịch lại phụ đề xong! Bạn có thể bấm Undo nếu muốn khôi phục bản dịch cũ.')
          }}
        />
      )}
    </div>
  )
}
