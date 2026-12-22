export interface MediaTrackAudio {
  index: number
  codec?: string | null
  language?: string | null
  title?: string | null
  channels?: number | null
  sample_rate?: number | null
}

export interface MediaTrackSubtitle {
  index: number
  codec?: string | null
  language?: string | null
  title?: string | null
  is_text_based: boolean
  is_default: boolean
  is_forced: boolean
  has_content?: boolean
  cue_count?: number
  sample_text?: string | null
}

export interface MediaFile {
  id: string
  project_id: string
  original_filename: string
  mime_type: string
  file_size_bytes: number
  duration_seconds: number
  width?: number | null
  height?: number | null
  fps?: number | null
  video_codec?: string | null
  source_format?: string
  audio_tracks: MediaTrackAudio[]
  subtitle_tracks: MediaTrackSubtitle[]
  detected_case: string
  has_audio: boolean
  has_embedded_subtitles: boolean
  has_valid_subtitle_track?: boolean
  has_burned_in_subtitles?: boolean
  burned_in_sample_texts?: string[]
  subtitle_source_summary?: string
  ocr_status?: 'not_run' | 'detected' | 'extracting' | 'paused' | 'extracted' | 'low_confidence' | 'failed' | string
  ocr_confidence_level?: 'high' | 'medium' | 'low' | 'none' | string
  ocr_avg_confidence?: number
  ocr_progress_percent?: number
  ocr_status_message?: string
  ocr_segment_count?: number
  ocr_frames_checked?: number
  ocr_frames_with_text?: number
  ocr_frames_empty?: number
  ocr_elapsed_seconds?: number
  ocr_current_interval_seconds?: number
  ocr_mode?: 'fast' | 'balanced' | 'accurate' | string
  ocr_roi_box?: { x: number; y: number; w: number; h: number } | null
  ocr_roi_boxes?: Array<{ x: number; y: number; w: number; h: number }>
  ocr_processed_seconds?: number
  ocr_speed_fps?: number
  ocr_eta_seconds?: number
  ocr_ram_mb?: number
  ocr_cpu_percent?: number
  ocr_coverage_ratio?: number
  ocr_missing_intervals?: Array<{ start_seconds: number; end_seconds: number; duration_seconds: number }>
  ocr_uncertain_gaps?: boolean
  ocr_debug_report?: Record<string, any> | null
  recommended_subtitle_mode?: string
  created_at: string
}

export interface JobChunk {
  id: string
  chunk_index: number
  start_seconds: number
  end_seconds: number
  overlap_start_seconds: number
  overlap_end_seconds: number
  status: string
  retry_count: number
  error_message?: string | null
}

export interface Job {
  id: string
  project_id: string
  state: string
  subtitle_mode: string
  provider_mode: string
  translation_style: string
  source_language: string
  target_language: string
  detected_language?: string | null
  selected_audio_stream?: number | null
  selected_subtitle_stream?: number | null
  chunk_duration_seconds: number
  overlap_seconds: number
  progress_percent: number
  current_step_message: string
  total_chunks: number
  completed_chunks: number
  failed_chunks: number
  error_message?: string | null
  checkpoint_data: Record<string, unknown>
  chunks: JobChunk[]
  started_at?: string | null
  finished_at?: string | null
  created_at: string
  updated_at: string
}

export interface ProjectSummary {
  id: string
  name: string
  description?: string | null
  source_type: 'local' | 'url'
  source_url?: string | null
  source_language: string
  target_language: string
  provider_mode: 'gemini_only' | 'gemini_high_quality'
  translation_style: string
  subtitle_mode: string
  status: string
  context_summary?: string | null
  characters: Array<{ name: string; pronouns?: string; notes?: string }>
  subtitle_style?: Record<string, any>
  created_at: string
  updated_at: string
  media?: MediaFile | null
  latest_job?: Job | null
  segment_count: number
  pending_review_count?: number
}

export interface SubtitleSegment {
  id: string
  project_id: string
  track_id: string
  segment_index: number
  start_seconds: number
  end_seconds: number
  original_text: string
  translated_text: string
  speaker_id?: string | null
  confidence?: number | null
  review_status: string
  review_note?: string | null
  validation_issues: string[]
  region_id?: string
  bbox?: { x: number; y: number; w: number; h: number } | null
  style_override?: Record<string, any> | null
  updated_at: string
}

export interface SubtitleTrack {
  id: string
  project_id: string
  name: string
  source_kind: string
  language: string
  stream_index?: number | null
  is_active: boolean
  style_config?: Record<string, any>
  created_at: string
}

export interface UrlInspectResponse {
  url: string
  title: string
  uploader?: string | null
  duration_seconds?: number | null
  thumbnail?: string | null
  extractor?: string | null
  estimated_size_bytes?: number | null
  has_subtitles: boolean
  subtitle_languages: string[]
  formats: Array<{
    format_id: string
    ext: string
    resolution?: string | null
    filesize_bytes?: number | null
    vcodec?: string | null
    acodec?: string | null
    note?: string | null
  }>
}

export interface GlossaryItem {
  id: string
  project_id: string
  source_term: string
  target_term: string
  category: string
  notes?: string | null
  created_at: string
}

export interface ProcessingLog {
  id: number
  project_id?: string | null
  job_id?: string | null
  stage: string
  level: string
  message: string
  created_at: string
}

export interface AssStyleConfig {
  preset?: string
  font_name: string
  font_size: number
  bold?: boolean
  italic?: boolean
  primary_color: string
  secondary_color: string
  outline_color: string
  back_color: string
  background_enabled?: boolean
  bg_opacity?: number
  bg_radius?: number
  bg_padding_x?: number
  bg_padding_y?: number
  bilingual_separate_bg?: boolean
  secondary_text_color?: string
  secondary_back_color?: string
  secondary_bg_opacity?: number
  border_style: number
  outline: number
  shadow: number
  alignment: number
  margin_v: number
  margin_l: number
  margin_r: number
  line_spacing?: number
  max_width_percent?: number
  bilingual_order?: 'translated_first' | 'original_first'
  pos_x?: number | null
  pos_y?: number | null
  mask_enabled?: boolean
  mask_auto_layout?: boolean
  mask_auto_size?: boolean
  mask_fixed_width_pct?: number | null
  mask_fixed_height_px?: number | null
  mask_max_width_pct?: number
  mask_max_height_pct?: number
  mask_min_font_size?: number
}

export interface SubtitleSuggestion {
  id: string
  project_id: string
  track_id: string
  segment_id: string
  segment_index?: number | null
  start_seconds?: number | null
  end_seconds?: number | null
  source_provider: string
  issue_type: string
  severity: string
  reason: string
  original_text_snapshot: string
  current_translation_snapshot: string
  suggested_translation?: string | null
  action_kind: string
  proposed_splits: Array<{
    start_seconds: number
    end_seconds: number
    original_text: string
    translated_text: string
    cps?: number
    line_count?: number
    max_line_chars?: number
  }>
  proposed_start_seconds?: number | null
  proposed_end_seconds?: number | null
  status: 'pending' | 'accepted' | 'rejected' | 'manually_edited'
  resolved_text?: string | null
  created_at: string
  updated_at: string
}

export interface SubtitleChangeHistory {
  id: string
  project_id: string
  track_id: string
  segment_id?: string | null
  suggestion_id?: string | null
  action: string
  summary: string
  is_undone: boolean
  created_at: string
}

export interface ExportQaReport {
  can_export_cleanly: boolean
  has_critical_errors: boolean
  pending_suggestions_count: number
  critical_errors_count: number
  warnings_count: number
  missing_translation_count: number
  too_long_count: number
  timestamp_issue_count: number
  items: Array<{
    segment_id: string
    segment_index: number
    severity: 'error' | 'warning'
    category: string
    message: string
  }>
}

export interface ExportJob {
  id: string
  project_id: string
  track_id: string
  format: 'mp4' | 'mkv'
  export_mode: 'burn_in' | 'soft'
  content_mode: string
  output_filename: string
  output_dir: string
  output_path: string
  state: string
  progress_percent: number
  status_message: string
  error_message?: string | null
  output_file_size_bytes?: number | null
  integrity_report: Record<string, any>
  download_url?: string | null
  created_at: string
  finished_at?: string | null
  updated_at: string
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(init?.headers || {}),
    },
  })
  if (!res.ok) {
    let detail = `Lỗi HTTP ${res.status}`
    try {
      const data = await res.json()
      if (data?.detail) {
        detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
      }
    } catch {
      // ignore parse failure
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  getHealth: () => apiFetch<any>('/api/health'),
  getDashboard: () => apiFetch<any>('/api/dashboard'),

  listProjects: () => apiFetch<ProjectSummary[]>('/api/projects'),
  getProject: (id: string) => apiFetch<ProjectSummary>(`/api/projects/${id}`),
  createProject: (body: Record<string, unknown>) =>
    apiFetch<ProjectSummary>('/api/projects', { method: 'POST', body: JSON.stringify(body) }),
  updateProject: (id: string, body: Record<string, unknown>) =>
    apiFetch<ProjectSummary>(`/api/projects/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
  deleteProject: (id: string) =>
    apiFetch<{
      deleted: boolean
      project_id?: string
      removed_files_count?: number
      freed_bytes?: number
    }>(`/api/projects/${id}`, { method: 'DELETE' }),

  uploadProjectVideo: (
    projectId: string,
    file: File,
    onProgress?: (percent: number) => void
  ): Promise<MediaFile> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `/api/projects/${projectId}/import`)
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onProgress) {
          onProgress(Math.round((e.loaded / e.total) * 100))
        }
      }
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText))
        } else {
          try {
            const err = JSON.parse(xhr.responseText)
            reject(new Error(err.detail || `Upload thất bại (${xhr.status})`))
          } catch {
            reject(new Error(`Upload thất bại (${xhr.status})`))
          }
        }
      }
      xhr.onerror = () => reject(new Error('Không thể kết nối backend khi tải video lên.'))
      const form = new FormData()
      form.append('file', file)
      xhr.send(form)
    }),

  inspectUrl: (projectId: string, url: string) =>
    apiFetch<UrlInspectResponse>(`/api/projects/${projectId}/import-url/inspect`, {
      method: 'POST',
      body: JSON.stringify({ url }),
    }),
  confirmUrlDownload: (projectId: string, url: string, formatId?: string) =>
    apiFetch<MediaFile>(`/api/projects/${projectId}/import-url/confirm`, {
      method: 'POST',
      body: JSON.stringify({ url, format_id: formatId }),
    }),
  probeProjectSubtitles: (projectId: string, scanBurnedIn = false) =>
    apiFetch<MediaFile>(
      `/api/projects/${projectId}/probe-subtitles?scan_burned_in=${scanBurnedIn ? 'true' : 'false'}`,
      { method: 'POST' }
    ),
  extractProjectOcr: (
    projectId: string,
    body?: {
      ocr_engine?: 'auto' | 'rapidocr' | 'gemini_vision'
      ocr_mode?: 'fast' | 'balanced' | 'accurate'
      sample_fps?: number
      sample_interval_seconds?: number
      roi_bottom_ratio?: number
      roi_box?: { x: number; y: number; w: number; h: number } | null
      roi_boxes?: Array<{ x: number; y: number; w: number; h: number }> | null
      auto_detect_region?: boolean
      force_rescan?: boolean
      sync?: boolean
    }
  ) =>
    apiFetch<{ media: MediaFile; track_id: string | null; segments: SubtitleSegment[] }>(
      `/api/projects/${projectId}/ocr/extract`,
      { method: 'POST', body: JSON.stringify(body || {}) }
    ),
  pauseProjectOcr: (projectId: string) =>
    apiFetch<{ media: MediaFile; track_id: string | null; segments: SubtitleSegment[] }>(
      `/api/projects/${projectId}/ocr/pause`,
      { method: 'POST' }
    ),
  resumeProjectOcr: (projectId: string) =>
    apiFetch<{ media: MediaFile; track_id: string | null; segments: SubtitleSegment[] }>(
      `/api/projects/${projectId}/ocr/resume`,
      { method: 'POST' }
    ),
  cancelProjectOcr: (projectId: string) =>
    apiFetch<{ media: MediaFile; track_id: string | null; segments: SubtitleSegment[] }>(
      `/api/projects/${projectId}/ocr/cancel`,
      { method: 'POST' }
    ),
  saveProjectOcrRoi: (
    projectId: string,
    body: {
      roi_box?: { x: number; y: number; w: number; h: number } | null
      roi_boxes?: Array<{ x: number; y: number; w: number; h: number }> | null
      ocr_mode?: 'fast' | 'balanced' | 'accurate'
    }
  ) =>
    apiFetch<{ media: MediaFile; track_id: string | null; segments: SubtitleSegment[] }>(
      `/api/projects/${projectId}/ocr/roi`,
      { method: 'PUT', body: JSON.stringify(body) }
    ),
  getProjectOcrStatus: (projectId: string) =>
    apiFetch<{ media: MediaFile; track_id: string | null; segments: SubtitleSegment[] }>(
      `/api/projects/${projectId}/ocr/status`
    ),

  importSubtitleFile: (projectId: string, file: File) => {
    const form = new FormData()
    form.append('file', file)
    return apiFetch<{ track_id: string; segment_count: number; detected_mode?: string }>(
      `/api/projects/${projectId}/import-subtitle`,
      { method: 'POST', body: form }
    )
  },

  listGlossary: (projectId: string) => apiFetch<GlossaryItem[]>(`/api/projects/${projectId}/glossary`),
  addGlossary: (projectId: string, body: Record<string, unknown>) =>
    apiFetch<GlossaryItem>(`/api/projects/${projectId}/glossary`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  deleteGlossary: (projectId: string, glossaryId: string) =>
    apiFetch<{ deleted: boolean }>(`/api/projects/${projectId}/glossary/${glossaryId}`, {
      method: 'DELETE',
    }),

  startJob: (projectId: string, body: Record<string, unknown>) =>
    apiFetch<Job>(`/api/projects/${projectId}/start`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  retranslateProject: (
    projectId: string,
    body: {
      model?: string
      translation_style?: string
      scope?: 'all' | 'untranslated_or_flagged' | 'selected'
      selected_segment_ids?: string[]
      preserve_manual_edits?: boolean
      save_model_as_default?: boolean
      track_id?: string
    }
  ) =>
    apiFetch<Job>(`/api/projects/${projectId}/retranslate`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  listJobs: () => apiFetch<Job[]>('/api/jobs'),
  getJob: (jobId: string) => apiFetch<Job>(`/api/jobs/${jobId}`),
  resumeJob: (jobId: string) => apiFetch<Job>(`/api/jobs/${jobId}/resume`, { method: 'POST' }),
  pauseJob: (jobId: string) => apiFetch<Job>(`/api/jobs/${jobId}/pause`, { method: 'POST' }),
  cancelJob: (jobId: string) => apiFetch<Job>(`/api/jobs/${jobId}/cancel`, { method: 'POST' }),
  retryJob: (jobId: string) => apiFetch<Job>(`/api/jobs/${jobId}/retry`, { method: 'POST' }),
  restartJob: (jobId: string) => apiFetch<Job>(`/api/jobs/${jobId}/restart`, { method: 'POST' }),

  getProjectSubtitles: (projectId: string, trackId?: string) =>
    apiFetch<{
      tracks: SubtitleTrack[]
      active_track: SubtitleTrack | null
      segments: SubtitleSegment[]
      style_config?: Record<string, any>
    }>(`/api/projects/${projectId}/subtitles${trackId ? `?track_id=${encodeURIComponent(trackId)}` : ''}`),
  getProjectStyle: (projectId: string) =>
    apiFetch<{ project_id: string; style_config: Record<string, any> }>(`/api/projects/${projectId}/style`),
  saveProjectStyle: (projectId: string, style: AssStyleConfig) =>
    apiFetch<{ project_id: string; style_config: Record<string, any> }>(`/api/projects/${projectId}/style`, {
      method: 'PUT',
      body: JSON.stringify(style),
    }),
  addSegment: (projectId: string, body: Record<string, unknown>) =>
    apiFetch<SubtitleSegment>(`/api/projects/${projectId}/subtitles`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  updateSegment: (segmentId: string, body: Record<string, unknown>) =>
    apiFetch<SubtitleSegment>(`/api/subtitles/${segmentId}`, {
      method: 'PUT',
      body: JSON.stringify(body),
    }),
  deleteSegment: (segmentId: string) =>
    apiFetch<{ deleted: boolean }>(`/api/subtitles/${segmentId}`, { method: 'DELETE' }),
  splitSegment: (segmentId: string, body: Record<string, unknown>) =>
    apiFetch<{ segments: SubtitleSegment[] }>(`/api/subtitles/${segmentId}/split`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  mergeSegment: (segmentId: string, nextSegmentId: string) =>
    apiFetch<{ segments: SubtitleSegment[] }>(`/api/subtitles/${segmentId}/merge`, {
      method: 'POST',
      body: JSON.stringify({ next_segment_id: nextSegmentId }),
    }),
  bulkSubtitles: (projectId: string, body: Record<string, unknown>) =>
    apiFetch<{ segments: SubtitleSegment[] }>(`/api/projects/${projectId}/subtitles/bulk`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  extendCpsTiming: (projectId: string) =>
    apiFetch<{ updated_count: number; segments: SubtitleSegment[] }>(
      `/api/projects/${projectId}/subtitles/extend-cps-timing`,
      { method: 'POST' }
    ),
  activateTrack: (projectId: string, trackId: string) =>
    apiFetch<{ active_track_id: string }>(`/api/projects/${projectId}/subtitles/tracks/${trackId}/activate`, {
      method: 'POST',
    }),
  exportSubtitles: (projectId: string, body: Record<string, unknown>) =>
    apiFetch<{
      export_id: string
      filename: string
      format: string
      content_mode: string
      file_size_bytes: number
      download_url: string
    }>(`/api/projects/${projectId}/export`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  listSuggestions: (projectId: string, statusFilter?: string) =>
    apiFetch<SubtitleSuggestion[]>(
      `/api/projects/${projectId}/suggestions${statusFilter ? `?status_filter=${encodeURIComponent(statusFilter)}` : ''}`
    ),
  scanSmartLength: (projectId: string, useAiShorten = false) =>
    apiFetch<{ created_count: number; suggestions: SubtitleSuggestion[] }>(
      `/api/projects/${projectId}/suggestions/scan-length`,
      { method: 'POST', body: JSON.stringify({ use_ai_shorten: useAiShorten }) }
    ),
  acceptSuggestion: (suggestionId: string) =>
    apiFetch<{ suggestion: SubtitleSuggestion; segments: SubtitleSegment[] }>(
      `/api/suggestions/${suggestionId}/accept`,
      { method: 'POST' }
    ),
  rejectSuggestion: (suggestionId: string) =>
    apiFetch<{ suggestion: SubtitleSuggestion; segments: SubtitleSegment[] }>(
      `/api/suggestions/${suggestionId}/reject`,
      { method: 'POST' }
    ),
  manualEditSuggestion: (suggestionId: string, translatedText: string, originalText?: string) =>
    apiFetch<{ suggestion: SubtitleSuggestion; segments: SubtitleSegment[] }>(
      `/api/suggestions/${suggestionId}/manual-edit`,
      {
        method: 'POST',
        body: JSON.stringify({ translated_text: translatedText, original_text: originalText }),
      }
    ),
  batchSuggestions: (
    projectId: string,
    action: 'accept_all' | 'reject_all' | 'accept_selected' | 'reject_selected',
    suggestionIds: string[] = []
  ) =>
    apiFetch<{ affected_count: number; segments: SubtitleSegment[]; suggestions: SubtitleSuggestion[] }>(
      `/api/projects/${projectId}/suggestions/batch`,
      {
        method: 'POST',
        body: JSON.stringify({ action, suggestion_ids: suggestionIds }),
      }
    ),

  listHistory: (projectId: string) =>
    apiFetch<SubtitleChangeHistory[]>(`/api/projects/${projectId}/history`),
  undoHistory: (projectId: string) =>
    apiFetch<{ undone_action: string; segments: SubtitleSegment[]; suggestions: SubtitleSuggestion[] }>(
      `/api/projects/${projectId}/history/undo`,
      { method: 'POST' }
    ),
  redoHistory: (projectId: string) =>
    apiFetch<{ redone_action: string; segments: SubtitleSegment[]; suggestions: SubtitleSuggestion[] }>(
      `/api/projects/${projectId}/history/redo`,
      { method: 'POST' }
    ),

  getExportQa: (projectId: string, contentMode = 'vietnamese') =>
    apiFetch<ExportQaReport>(`/api/projects/${projectId}/export/qa?content_mode=${encodeURIComponent(contentMode)}`),
  startVideoExport: (projectId: string, body: Record<string, unknown>) =>
    apiFetch<ExportJob>(`/api/projects/${projectId}/export/video`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  listExportJobs: (projectId: string) =>
    apiFetch<ExportJob[]>(`/api/projects/${projectId}/export/jobs`),
  getExportJob: (exportJobId: string) =>
    apiFetch<ExportJob>(`/api/exports/jobs/${exportJobId}`),
  cancelExportJob: (exportJobId: string) =>
    apiFetch<ExportJob>(`/api/exports/jobs/${exportJobId}/cancel`, { method: 'POST' }),
  retryExportJob: (exportJobId: string) =>
    apiFetch<ExportJob>(`/api/exports/jobs/${exportJobId}/retry`, { method: 'POST' }),

  getProvidersStatus: () =>
    apiFetch<any>('/api/providers/status'),
  saveProviderSettings: (body: Record<string, unknown>) =>
    apiFetch<any>('/api/providers/settings', { method: 'PUT', body: JSON.stringify(body) }),
  testGemini: (body: { api_key?: string; model?: string }) =>
    apiFetch<any>('/api/providers/gemini/test', { method: 'POST', body: JSON.stringify(body) }),
  fetchGeminiModels: (body: { api_key?: string }) =>
    apiFetch<any>('/api/providers/gemini/models', { method: 'POST', body: JSON.stringify(body) }),

  getSettings: () => apiFetch<any>('/api/settings'),
  saveSettings: (body: Record<string, unknown>) =>
    apiFetch<any>('/api/settings', { method: 'PUT', body: JSON.stringify(body) }),
  resetSettings: () =>
    apiFetch<any>('/api/settings/reset', { method: 'POST' }),

  listLogs: (params?: { project_id?: string; level?: string; limit?: number }) => {
    const qs = new URLSearchParams()
    if (params?.project_id) qs.set('project_id', params.project_id)
    if (params?.level) qs.set('level', params.level)
    if (params?.limit) qs.set('limit', String(params.limit))
    return apiFetch<ProcessingLog[]>(`/api/logs?${qs.toString()}`)
  },
  clearLogs: (projectId?: string) =>
    apiFetch<{ cleared: boolean }>(
      `/api/logs${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ''}`,
      { method: 'DELETE' }
    ),

  // Local-Only TTS & Dubbing APIs
  getDubbingEngines: () => apiFetch<any>('/api/dubbing/engines'),
  getDubbingEnginesStatus: (refresh = false) =>
    apiFetch<any>(`/api/dubbing/engines/status${refresh ? '?refresh=true' : ''}`),
  installDubbingEngine: (engineId: string, body?: { precision?: 'int8' | 'fp32'; download_model?: boolean }) =>
    apiFetch<any>(`/api/dubbing/engines/${encodeURIComponent(engineId)}/install`, {
      method: 'POST',
      body: JSON.stringify(body || {}),
    }),
  testDubbingEngine: (engineId: string) =>
    apiFetch<any>(`/api/dubbing/engines/${encodeURIComponent(engineId)}/test`, { method: 'POST' }),

  getDubbingWorkerStatus: () => apiFetch<any>('/api/dubbing/worker/status'),
  startDubbingWorker: () => apiFetch<any>('/api/dubbing/worker/start', { method: 'POST' }),
  stopDubbingWorker: () => apiFetch<any>('/api/dubbing/worker/stop', { method: 'POST' }),
  loadDubbingModel: (body: { engine_id: 'vieneu'; precision: 'int8' | 'fp32' }) =>
    apiFetch<any>('/api/dubbing/worker/load', { method: 'POST', body: JSON.stringify(body) }),
  unloadDubbingModel: () => apiFetch<any>('/api/dubbing/worker/unload', { method: 'POST' }),
  pauseDubbingWorker: () => apiFetch<any>('/api/dubbing/worker/pause', { method: 'POST' }),
  resumeDubbingWorker: () => apiFetch<any>('/api/dubbing/worker/resume', { method: 'POST' }),
  cancelDubbingWorker: () => apiFetch<any>('/api/dubbing/worker/cancel', { method: 'POST' }),
  updateDubbingWorkerProfile: (body: Record<string, unknown>) =>
    apiFetch<any>('/api/dubbing/worker/profile', { method: 'POST', body: JSON.stringify(body) }),

  listDubbingVoices: (params?: { provider_id?: string; project_id?: string; include_disabled?: boolean }) => {
    const qs = new URLSearchParams()
    if (params?.provider_id) qs.set('provider_id', params.provider_id)
    if (params?.project_id) qs.set('project_id', params.project_id)
    if (params?.include_disabled) qs.set('include_disabled', 'true')
    return apiFetch<{ voices: TTSVoiceProfile[]; warnings: string[] }>(`/api/dubbing/voices?${qs.toString()}`)
  },
  previewDubbingVoice: (body: {
    provider_id: 'vieneu'
    voice_id: string
    project_id?: string
    text?: string
    precision?: 'int8' | 'fp32'
  }) =>
    apiFetch<any>('/api/dubbing/voices/preview', { method: 'POST', body: JSON.stringify(body) }),
  cloneDubbingVoice: (form: FormData) =>
    apiFetch<{ ok: boolean; voice: TTSVoiceProfile }>('/api/dubbing/voices/clone', { method: 'POST', body: form }),
  deleteDubbingVoice: (voiceId: string, force = false) =>
    apiFetch<{ deleted: boolean; voice_id: string; requires_confirmation?: boolean; usage?: any; message?: string }>(
      `/api/dubbing/voices/${encodeURIComponent(voiceId)}${force ? '?force=true' : ''}`,
      { method: 'DELETE' }
    ),
  updateDubbingVoiceMetadata: (
    voiceId: string,
    body: {
      description?: string
      gender?: string
      accent?: string
      age_group?: string
      voice_tone?: string[]
      style?: string[]
    }
  ) =>
    apiFetch<{
      ok: boolean
      voice_id: string
      description: string
      gender?: string
      age_group?: string
      voice_tone?: string[]
      style?: string[]
    }>(
      `/api/dubbing/voices/${encodeURIComponent(voiceId)}/metadata`,
      { method: 'PUT', body: JSON.stringify(body) }
    ),
  hideDubbingVoice: (voiceId: string) =>
    apiFetch<{ ok: boolean; voice_id: string; hidden: boolean }>(
      `/api/dubbing/voices/${encodeURIComponent(voiceId)}/hide`,
      { method: 'POST' }
    ),
  restoreDubbingVoice: (voiceId: string) =>
    apiFetch<{ ok: boolean; voice_id: string; hidden: boolean }>(
      `/api/dubbing/voices/${encodeURIComponent(voiceId)}/restore`,
      { method: 'POST' }
    ),
  assignSpeakerVoice: (speakerId: string, body: Record<string, unknown>) =>
    apiFetch<any>(`/api/dubbing/speakers/${encodeURIComponent(speakerId)}/voice`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  getProjectDubbingSummary: (projectId: string, mode?: 'single_voice' | 'multi_speaker') =>
    apiFetch<{
      exists: boolean
      mode?: string
      has_any_dubbed_audio: boolean
      mixed_audio_available: boolean
      mixed_single_audio_available?: boolean
      mixed_multi_audio_available?: boolean
      source_mode: string
      counts: { total: number; completed: number; cached: number; pending: number; failed: number }
      dubbed_subtitle_segment_ids?: string[]
    }>(`/api/projects/${projectId}/dubbing/summary${mode ? `?mode=${encodeURIComponent(mode)}` : ''}`),
  getProjectDubbing: (projectId: string, trackId?: string, mode?: 'single_voice' | 'multi_speaker') => {
    const qs = new URLSearchParams()
    if (trackId) qs.set('track_id', trackId)
    if (mode) qs.set('mode', mode)
    const qstr = qs.toString()
    return apiFetch<DubbingProjectState>(`/api/projects/${projectId}/dubbing${qstr ? `?${qstr}` : ''}`)
  },
  syncProjectDubbing: (projectId: string, mode?: 'single_voice' | 'multi_speaker') =>
    apiFetch<DubbingProjectState>(
      `/api/projects/${projectId}/dubbing/sync${mode ? `?mode=${encodeURIComponent(mode)}` : ''}`,
      { method: 'POST' }
    ),
  aiSmartMapDubbingVoices: (
    projectId: string,
    body?: { separate_speakers?: boolean; force_refresh?: boolean }
  ) =>
    apiFetch<{
      ok: boolean
      source: 'gemini_ai' | 'local_fallback'
      model?: string
      warning?: string | null
      diarization?: Record<string, any> | null
      mappings: AiVoiceMappingItem[]
      cached?: boolean
      state: DubbingProjectState
    }>(`/api/projects/${projectId}/dubbing/ai-smart-map`, {
      method: 'POST',
      body: JSON.stringify(body || {}),
    }),
  applyAiSmartDubbingMap: (
    projectId: string,
    body: { mappings: AiVoiceMappingItem[]; overwrite_manual?: boolean }
  ) =>
    apiFetch<{
      ok: boolean
      applied_speakers: string[]
      skipped_manual_speakers: string[]
      state: DubbingProjectState
    }>(`/api/projects/${projectId}/dubbing/ai-smart-map/apply`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  updateProjectDubbingSettings: (projectId: string, body: Record<string, unknown>) =>
    apiFetch<DubbingProjectState>(`/api/projects/${projectId}/dubbing/settings`, {
      method: 'PUT',
      body: JSON.stringify(body),
    }),
  updateDubbingSegment: (projectId: string, segmentId: string, body: Record<string, unknown>) =>
    apiFetch<DubbingSegment>(`/api/projects/${projectId}/dubbing/segments/${segmentId}`, {
      method: 'PUT',
      body: JSON.stringify(body),
    }),
  generateProjectDubbing: (
    projectId: string,
    body?: { mode?: 'single_voice' | 'multi_speaker'; segment_ids?: string[]; speaker_key?: string; force_regenerate?: boolean }
  ) =>
    apiFetch<DubbingJob>(`/api/projects/${projectId}/dubbing/generate`, {
      method: 'POST',
      body: JSON.stringify(body || {}),
    }),
  retryDubbingSegment: (projectId: string, segmentId: string, mode?: 'single_voice' | 'multi_speaker') =>
    apiFetch<DubbingJob>(
      `/api/projects/${projectId}/dubbing/segments/${segmentId}/retry${mode ? `?mode=${encodeURIComponent(mode)}` : ''}`,
      { method: 'POST' }
    ),
  mixProjectDubbing: (projectId: string, mode?: 'single_voice' | 'multi_speaker') =>
    apiFetch<DubbingJob>(`/api/projects/${projectId}/dubbing/mix`, {
      method: 'POST',
      body: JSON.stringify(mode ? { mode } : {}),
    }),
  clearModeSyncedAudio: (projectId: string, mode: 'single_voice' | 'multi_speaker') =>
    apiFetch<{ cleared: boolean; mode: string; removed_files: number; freed_mb: number; shared_cache_preserved: boolean }>(
      `/api/projects/${projectId}/dubbing/mode-synced?mode=${encodeURIComponent(mode)}`,
      { method: 'DELETE' }
    ),
  resetModeDubbing: (projectId: string, mode: 'single_voice' | 'multi_speaker') =>
    apiFetch<{
      reset: boolean
      mode: string
      removed_files: number
      removed_cache_files: number
      preserved_shared_cache: number
      freed_mb: number
    }>(`/api/projects/${projectId}/dubbing/mode?mode=${encodeURIComponent(mode)}`, { method: 'DELETE' }),
  exportProjectDubbing: (
    projectId: string,
    body: {
      mode: 'single_voice' | 'multi_speaker'
      format: 'mp4' | 'wav' | 'm4a' | 'mp3'
      output_filename?: string
      keep_original_audio_track?: boolean
      include_subtitles?: 'none' | 'soft' | 'burn_in'
      subtitle_content_mode?: 'vietnamese' | 'original' | 'bilingual'
      bilingual_order?: 'translated_first' | 'original_first'
    }
  ) =>
    apiFetch<any>(`/api/projects/${projectId}/dubbing/export`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  getDubbingCacheStats: (projectId: string) => apiFetch<any>(`/api/projects/${projectId}/dubbing/cache`),
  clearDubbingCache: (projectId: string) =>
    apiFetch<any>(`/api/projects/${projectId}/dubbing/cache`, { method: 'DELETE' }),
  pauseDubbingJob: (jobId: string) => apiFetch<DubbingJob>(`/api/dubbing/jobs/${jobId}/pause`, { method: 'POST' }),
  resumeDubbingJob: (jobId: string) => apiFetch<DubbingJob>(`/api/dubbing/jobs/${jobId}/resume`, { method: 'POST' }),
  cancelDubbingJob: (jobId: string) => apiFetch<DubbingJob>(`/api/dubbing/jobs/${jobId}/cancel`, { method: 'POST' }),
  // Audio-only Speaker Diarization APIs
  getSpeakerModelsStatus: () => apiFetch<any>('/api/speakers/models/status'),
  downloadSpeakerModels: (force = false) =>
    apiFetch<{ ok: boolean; downloaded: string[]; skipped: string[]; models: any }>('/api/speakers/models/download', {
      method: 'POST',
      body: JSON.stringify({ force }),
    }),
  getProjectSpeakers: (projectId: string) =>
    apiFetch<SpeakerStatePayload>(`/api/projects/${projectId}/speakers`),
  analyzeProjectSpeakers: (
    projectId: string,
    body?: { cluster_threshold?: number; auto_assign_voices?: boolean; audio_stream_index?: number; fresh_reset?: boolean }
  ) =>
    apiFetch<SpeakerJob>(`/api/projects/${projectId}/speakers/analyze`, {
      method: 'POST',
      body: JSON.stringify(body || {}),
    }),
  cancelSpeakerJob: (jobId: string) =>
    apiFetch<SpeakerJob>(`/api/speakers/jobs/${jobId}/cancel`, { method: 'POST' }),
  renameSpeaker: (projectId: string, speakerUuid: string, displayName: string) =>
    apiFetch<SpeakerStatePayload>(`/api/projects/${projectId}/speakers/${encodeURIComponent(speakerUuid)}/rename`, {
      method: 'PUT',
      body: JSON.stringify({ display_name: displayName }),
    }),
  updateSpeakerVoice: (
    projectId: string,
    speakerUuid: string,
    body: { voice_id?: string; style?: string; speech_rate?: number; volume?: number }
  ) =>
    apiFetch<SpeakerStatePayload>(`/api/projects/${projectId}/speakers/${encodeURIComponent(speakerUuid)}/voice`, {
      method: 'PUT',
      body: JSON.stringify(body),
    }),
  mergeSpeakers: (projectId: string, sourceSpeakerUuid: string, targetSpeakerUuid: string) =>
    apiFetch<SpeakerStatePayload>(`/api/projects/${projectId}/speakers/merge`, {
      method: 'POST',
      body: JSON.stringify({ source_speaker_uuid: sourceSpeakerUuid, target_speaker_uuid: targetSpeakerUuid }),
    }),
  splitSpeaker: (
    projectId: string,
    body: {
      source_speaker_uuid: string
      subtitle_segment_ids: string[]
      new_display_name?: string
      new_voice_id?: string
    }
  ) =>
    apiFetch<SpeakerStatePayload>(`/api/projects/${projectId}/speakers/split`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  assignSegmentSpeaker: (projectId: string, subtitleSegmentId: string, speakerUuid: string | null) =>
    apiFetch<SpeakerStatePayload>(
      `/api/projects/${projectId}/speakers/segments/${encodeURIComponent(subtitleSegmentId)}/assign`,
      { method: 'PUT', body: JSON.stringify({ speaker_uuid: speakerUuid }) }
    ),
  overrideSegmentVoice: (projectId: string, subtitleSegmentId: string, voiceId: string | null) =>
    apiFetch<SpeakerStatePayload>(
      `/api/projects/${projectId}/speakers/segments/${encodeURIComponent(subtitleSegmentId)}/voice`,
      { method: 'PUT', body: JSON.stringify({ voice_id: voiceId }) }
    ),
  recommendSpeakerVoices: (projectId: string, applyToUnlocked = false) =>
    apiFetch<{
      ok: boolean
      engine: string
      voices_considered: number
      recommendations: Array<Record<string, any>>
      state: SpeakerStatePayload
    }>(`/api/projects/${projectId}/speakers/recommend-voices`, {
      method: 'POST',
      body: JSON.stringify({ apply_to_unlocked: applyToUnlocked }),
    }),
  confirmSpeakerVoice: (projectId: string, speakerUuid: string, voiceId?: string) =>
    apiFetch<SpeakerStatePayload>(
      `/api/projects/${projectId}/speakers/${encodeURIComponent(speakerUuid)}/confirm-voice`,
      { method: 'POST', body: JSON.stringify(voiceId ? { voice_id: voiceId } : {}) }
    ),
  undoSpeakerCorrection: (projectId: string) =>
    apiFetch<SpeakerStatePayload & { undone_operation?: { id: string; operation_type: string; summary: string } }>(
      `/api/projects/${projectId}/speakers/undo`,
      { method: 'POST' }
    ),
}

export interface TTSVoiceProfile {
  voice_id: string
  provider_id: 'vieneu' | string
  display_name: string
  source?: string
  is_custom?: boolean
  gender?: 'male' | 'female' | 'neutral' | 'unknown' | string | null
  age_group?: 'child' | 'young' | 'middle_aged' | 'elderly' | 'unknown' | string
  voice_tone?: string[]
  style?: string[]
  language: string
  accent?: string | null
  voice_type: 'PRESET' | 'CLONED'
  reference_audio_path?: string | null
  model_version?: string
  description?: string
  featured_rank?: number | null
  style_tag?: string | null
  project_id?: string | null
  created_at?: string | null
  is_disabled?: boolean
  metadata?: Record<string, any>
}

export interface AiVoiceMappingItem {
  speaker_id: string
  character_name: string
  selected_voice_id: string
  selected_voice_name: string
  engine: string
  reason: string
  confidence: number
  alternatives: string[]
  needs_review: boolean
}

export interface DubbingSpeaker {
  id: string
  speaker_uuid?: string
  dubbing_project_id: string
  speaker_key: string
  display_name: string
  provider_id: string
  model_id: string
  voice_id: string
  reference_audio_path?: string | null
  voice_inconsistency_warning?: string | null
  default_style: string
  speech_rate: number
  volume: number
  status?: string
  confidence?: number | null
  turn_count?: number
  total_speech_seconds?: number
  pitch_band?: string
  vocal_group?: string
  is_auto_detected?: boolean
  notes?: string | null
}

export interface DubbingSegmentProsody {
  emotion: string
  emotion_vi: string
  spoken_text: string
  temperature: number
  top_k: number
  top_p: number
  pitch_semitones: number
  delivery_rate: number
  energy_gain: number
  style: string
  source: string
  custom_spoken: boolean
}

export interface DubbingSegment {
  id: string
  dubbing_project_id: string
  subtitle_segment_id: string
  track_id: string
  region_id: string
  segment_index: number
  source_text: string
  translated_text: string
  review_status: string
  start_ms: number
  end_ms: number
  speaker_id?: string | null
  speaker_uuid?: string | null
  speaker_voice_id?: string | null
  voice_id: string
  voice_override_id?: string | null
  voice_source?: 'segment_override' | 'speaker_default' | 'project_default' | string
  diarization_confidence?: number | null
  diarization_status?: string
  multi_speaker_overlap?: boolean
  style: string
  provider: string
  model_id: string
  cache_key?: string | null
  audio_duration_ms?: number | null
  effective_start_ms?: number | null
  effective_end_ms?: number | null
  playback_rate: number
  volume: number
  offset_ms: number
  generation_status: 'PENDING' | 'PROCESSING' | 'COMPLETED' | 'SYNCED' | 'FAILED' | 'CACHED' | 'SKIPPED' | string
  sync_warning?: string | null
  error_message?: string | null
  rate_locked: boolean
  has_audio: boolean
  prosody?: DubbingSegmentProsody
}

export interface DubbingJob {
  id: string
  dubbing_project_id: string
  project_id: string
  job_type: string
  mode?: 'single_voice' | 'multi_speaker' | string | null
  state: string
  progress_percent: number
  current_step_message: string
  total_items: number
  completed_items: number
  failed_items: number
  error_message?: string | null
  output_path?: string | null
  started_at?: string | null
  finished_at?: string | null
}

export interface DubbingModeSummary {
  mode: 'single_voice' | 'multi_speaker' | string
  counts: {
    total: number
    pending: number
    processing: number
    completed: number
    failed: number
    cached: number
    skipped: number
  }
  mixed_audio_available: boolean
  mixed_audio_path?: string | null
  mixed_size_mb?: number
  updated_at?: string | null
  synced_disk?: {
    file_count: number
    total_bytes: number
    total_mb: number
  }
}

export interface DubbingProjectState {
  active_mode?: 'single_voice' | 'multi_speaker' | string
  mode_summaries?: {
    single_voice: DubbingModeSummary
    multi_speaker: DubbingModeSummary
  }
  dubbing_project: {
    id: string
    project_id: string
    track_id?: string | null
    approval_mode: string
    mode: string
    persisted_mode?: string
    provider: 'vieneu' | string
    model_id: string
    language_code: string
    default_voice_id: string
    default_style: string
    default_speech_rate: number
    status: string
    mix_settings: Record<string, any>
    separation_mode: string
    separation_quality_note?: string | null
    separated_stems_available?: boolean
    expressive_mode?: boolean
    mixed_audio_mtime?: number
    mixed_audio_available: boolean
    mixed_single_audio_available?: boolean
    mixed_multi_audio_available?: boolean
    legacy_gemini_migrated: boolean
  }
  speakers: DubbingSpeaker[]
  segments: DubbingSegment[]
  counts: {
    total: number
    pending: number
    processing: number
    completed: number
    failed: number
    cached: number
    skipped: number
  }
  latest_job: DubbingJob | null
  cache_stats: {
    file_count: number
    total_bytes: number
    total_mb: number
    cache_dir: string
  }
}

export interface SpeakerSampleClip {
  turn_id: string
  start_time: number
  end_time: number
  duration_seconds: number
  confidence: number
  is_anchor: boolean
}

export interface AudioSpeakerProfile {
  id: string
  speaker_uuid: string
  speaker_key: string
  display_name: string
  voice_id: string
  voice_locked?: boolean
  recommended_voice_id?: string | null
  recommendation_confidence?: number | null
  recommendation_reason?: string[]
  recommendation_alternatives?: Array<{
    voice_id: string
    display_name: string
    score: number
    gender?: string
    age_group?: string
  }>
  acoustic_profile?: Record<string, any>
  provider_id: string
  default_style: string
  speech_rate: number
  volume: number
  status: string
  confidence?: number | null
  turn_count: number
  segment_count: number
  total_speech_seconds: number
  embedding_cohesion?: number | null
  f0_median_hz?: number | null
  pitch_band: string
  vocal_group: string
  vocal_group_confidence: number
  is_auto_detected: boolean
  sample_clips: SpeakerSampleClip[]
}

export interface SpeakerReviewItem {
  dubbing_segment_id: string
  subtitle_segment_id: string
  segment_index: number
  start_ms: number
  end_ms: number
  original_text: string
  translated_text: string
  suggested_speaker_uuid?: string | null
  diarization_confidence?: number | null
  status: string
  multi_speaker_overlap: boolean
}

export interface SpeakerJob {
  id: string
  dubbing_project_id: string
  project_id: string
  state: string
  progress_percent: number
  current_step_message: string
  error_message?: string | null
  metrics?: Record<string, any>
  started_at?: string | null
  finished_at?: string | null
}

export interface SpeakerStatePayload {
  project_id: string
  dubbing_project_id: string
  mode: string
  ui_state: 'not_analyzed' | 'analyzing' | 'completed' | 'partial_ambiguous' | 'awaiting_review' | 'model_error' | 'worker_busy' | string
  models: {
    ready: boolean
    missing_models: string[]
    dependencies_ok: boolean
    dependency_error?: string | null
    seg_size_mb: number
    emb_size_mb: number
  }
  audio_source_available: boolean
  audio_source_kind: string
  speakers: AudioSpeakerProfile[]
  review_queue: SpeakerReviewItem[]
  counts: {
    speakers: number
    turns: number
    segments_total: number
    segments_assigned: number
    segments_ambiguous: number
    segments_needs_review: number
    voice_overrides: number
  }
  corrections: Array<{
    id: string
    operation_type: string
    summary: string
    is_undone: boolean
    created_at?: string | null
  }>
  can_undo: boolean
  latest_job: SpeakerJob | null
}
