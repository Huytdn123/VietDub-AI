import React, { useMemo, useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { AlertTriangle, Scissors, ShieldCheck, Upload, Volume2 } from 'lucide-react'
import { api, TTSVoiceProfile } from '../../lib/api'
import { Button, Input, Label, Modal, Select, Switch } from '../ui/primitives'

interface Props {
  open: boolean
  onClose: () => void
  projectId: string
  providerId: string
  supportsLocalCloning: boolean
  onCloned: (voice: TTSVoiceProfile) => void
}

export function VoiceCloneModal({
  open,
  onClose,
  projectId,
  providerId,
  supportsLocalCloning,
  onCloned,
}: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [displayName, setDisplayName] = useState('')
  const [gender, setGender] = useState('')
  const [accent, setAccent] = useState('')
  const [clipStart, setClipStart] = useState('0')
  const [clipEnd, setClipEnd] = useState('')
  const [durationSec, setDurationSec] = useState<number | null>(null)
  const [denoise, setDenoise] = useState(true)
  const [allowGlobal, setAllowGlobal] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [clonedVoice, setClonedVoice] = useState<TTSVoiceProfile | null>(null)
  const [previewAudioUrl, setPreviewAudioUrl] = useState<string | null>(null)

  const objectUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file])

  const cloneMut = useMutation({
    mutationFn: async () => {
      if (!file) throw new Error('Vui lòng chọn file WAV hoặc MP3 tham chiếu.')
      const fd = new FormData()
      fd.append('project_id', projectId)
      fd.append('provider_id', providerId)
      fd.append('display_name', displayName.trim() || file.name.replace(/\.[^.]+$/, ''))
      if (gender) fd.append('gender', gender)
      if (accent) fd.append('accent', accent)
      if (clipStart.trim()) fd.append('clip_start_sec', clipStart.trim())
      if (clipEnd.trim()) fd.append('clip_end_sec', clipEnd.trim())
      fd.append('denoise', String(denoise))
      fd.append('allow_global_reuse', String(allowGlobal))
      fd.append('file', file)
      return api.cloneDubbingVoice(fd)
    },
    onSuccess: async (res) => {
      setErrorMsg(null)
      setClonedVoice(res.voice)
      onCloned(res.voice)
      try {
        const prev = await api.previewDubbingVoice({
          provider_id: 'vieneu',
          voice_id: res.voice.voice_id,
          project_id: projectId,
          text: 'Xin chào, đây là giọng nói vừa được nhân bản cục bộ trên máy bạn.',
        })
        if (prev?.preview_url) setPreviewAudioUrl(prev.preview_url)
      } catch {
        // non-fatal preview fail
      }
    },
    onError: (err: any) => setErrorMsg(err?.message || 'Clone giọng thất bại.'),
  })

  return (
    <Modal open={open} onClose={onClose} title="Nhân bản giọng nói cục bộ (Offline Voice Cloning)" maxWidth="max-w-2xl">
      <div className="space-y-4 text-xs">
        {!supportsLocalCloning && (
          <div className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-amber-200">
            <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
            <div>
              Engine hiện tại (<strong>{providerId}</strong>) không có voice encoder cục bộ cho WAV/MP3. Hãy chuyển sang{' '}
              <strong>VieNeu-TTS v3 Turbo</strong> để clone giọng trực tiếp không cần internet.
            </div>
          </div>
        )}

        <div className="rounded-lg border border-[#232734] bg-[#0E1016] p-3 text-slate-300 flex items-start gap-2">
          <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-400 mt-0.5" />
          <div>
            Audio tham chiếu được xử lý 100% offline trên CPU bằng <code>speaker_encoder.onnx</code> và lưu riêng trong phạm
            vi dự án (trừ khi bạn chủ động cho phép dùng chung). Khuyến nghị clip sạch <strong>3–15 giây</strong>, ít tạp
            âm.
          </div>
        </div>

        {errorMsg && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-rose-200">{errorMsg}</div>
        )}

        <div>
          <Label>Chọn file âm thanh tham chiếu (WAV / MP3 / M4A / FLAC)</Label>
          <label className="mt-1 flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-dashed border-[#2F374C] bg-[#0B0C10] px-4 py-5 text-slate-300 hover:border-[#315EFB] hover:text-white">
            <Upload className="h-4 w-4 text-[#7BA0FF]" />
            <span>{file ? `${file.name} (${(file.size / 1024).toFixed(0)} KB)` : 'Nhấn để chọn file WAV/MP3...'}</span>
            <input
              type="file"
              accept=".wav,.mp3,.m4a,.flac,.ogg,audio/*"
              className="hidden"
              onChange={(e) => {
                const picked = e.target.files?.[0] || null
                setFile(picked)
                setClonedVoice(null)
                setPreviewAudioUrl(null)
                setErrorMsg(null)
                if (picked && !displayName) {
                  setDisplayName(picked.name.replace(/\.[^.]+$/, ''))
                }
              }}
            />
          </label>
        </div>

        {objectUrl && (
          <div className="space-y-2 rounded-lg border border-[#232734] bg-[#0B0C10] p-3">
            <div className="flex items-center justify-between text-slate-300">
              <span className="flex items-center gap-1.5 font-medium">
                <Volume2 className="h-3.5 w-3.5 text-[#7BA0FF]" /> Nghe trước &amp; kiểm tra đoạn cắt tham chiếu
              </span>
              {durationSec !== null && <span className="font-mono text-slate-400">Tổng: {durationSec.toFixed(1)}s</span>}
            </div>
            <audio
              controls
              src={objectUrl}
              className="w-full h-8"
              onLoadedMetadata={(e) => {
                const dur = e.currentTarget.duration
                if (Number.isFinite(dur)) {
                  setDurationSec(dur)
                  setClipEnd(String(Math.min(12, Math.max(3, Math.round(dur * 10) / 10))))
                }
              }}
            />
            <div className="grid grid-cols-2 gap-3 pt-1">
              <div>
                <Label className="flex items-center gap-1">
                  <Scissors className="h-3 w-3" /> Bắt đầu cắt (giây)
                </Label>
                <Input value={clipStart} onChange={(e) => setClipStart(e.target.value)} type="number" min={0} step={0.5} />
              </div>
              <div>
                <Label>Kết thúc cắt (giây, khuyến nghị dài 3–15s)</Label>
                <Input value={clipEnd} onChange={(e) => setClipEnd(e.target.value)} type="number" min={1} step={0.5} />
              </div>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div>
            <Label>Tên giọng hiển thị</Label>
            <Input
              placeholder="Ví dụ: MC Nam 01"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
            />
          </div>
          <div>
            <Label>Giới tính (tùy chọn)</Label>
            <Select value={gender} onChange={(e) => setGender(e.target.value)}>
              <option value="">Chưa gắn</option>
              <option value="male">Nam</option>
              <option value="female">Nữ</option>
            </Select>
          </div>
          <div>
            <Label>Vùng miền (tùy bạn xác nhận)</Label>
            <Select value={accent} onChange={(e) => setAccent(e.target.value)}>
              <option value="">Không xác định</option>
              <option value="Bắc">Bắc</option>
              <option value="Trung">Trung</option>
              <option value="Nam">Nam</option>
            </Select>
          </div>
        </div>

        <div className="space-y-2 rounded-lg border border-[#232734] bg-[#0E1016] p-3">
          <div className="flex items-center justify-between">
            <span>Khử nhiễu tự động bằng ONNX Denoiser trước khi clone</span>
            <Switch checked={denoise} onChange={setDenoise} />
          </div>
          <div className="flex items-center justify-between text-slate-400">
            <span>Cho phép dùng lại giọng clone này ở các dự án khác trên máy</span>
            <Switch checked={allowGlobal} onChange={setAllowGlobal} />
          </div>
        </div>

        {clonedVoice && (
          <div className="space-y-2 rounded-lg border border-emerald-500/35 bg-emerald-500/10 p-3 text-emerald-200">
            <div className="font-semibold">Đã lưu giọng clone: {clonedVoice.display_name}</div>
            {previewAudioUrl && (
              <div className="space-y-1">
                <div className="text-[11px] text-emerald-300">Nghe thử giọng vừa clone:</div>
                <audio controls src={previewAudioUrl} className="w-full h-8" />
              </div>
            )}
          </div>
        )}

        <div className="flex justify-end gap-2 pt-1">
          <Button variant="secondary" onClick={onClose}>
            Đóng
          </Button>
          <Button
            onClick={() => cloneMut.mutate()}
            disabled={!supportsLocalCloning || !file || cloneMut.isPending}
          >
            {cloneMut.isPending ? 'Đang trích xuất giọng...' : 'Tạo & Lưu giọng Clone'}
          </Button>
        </div>
      </div>
    </Modal>
  )
}
