import React, { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Captions,
  Cpu,
  FolderKanban,
  LayoutDashboard,
  Mic,
  PlusCircle,
  ScrollText,
  Settings,
  ShieldCheck,
} from 'lucide-react'
import { api } from '../lib/api'
import { cn, getActiveProjectIdSession, setActiveProjectIdSession } from '../lib/utils'

const NAV_ITEMS = [
  { to: '/', label: 'Tổng quan', icon: LayoutDashboard, end: true },
  { to: '/new', label: 'Tạo dự án mới', icon: PlusCircle },
  { to: '/projects', label: 'Dự án', icon: FolderKanban },
  { to: '/editor', label: 'Trình chỉnh sửa phụ đề', icon: Captions },
  { to: '/dubbing', label: 'Lồng tiếng Local', icon: Mic },
  { to: '/providers', label: 'Nhà cung cấp AI', icon: Cpu },
  { to: '/settings', label: 'Cài đặt', icon: Settings },
  { to: '/logs', label: 'Nhật ký', icon: ScrollText },
]

export function Layout() {
  const location = useLocation()
  const [sessionProjectId, setSessionProjectId] = useState<string>(() => getActiveProjectIdSession())

  useEffect(() => {
    const m = location.pathname.match(/^\/(?:projects|editor|dubbing)\/([^/]+)/)
    const qId = new URLSearchParams(location.search).get('id')
    if (m && m[1]) {
      setActiveProjectIdSession(m[1])
      setSessionProjectId(m[1])
    } else if (location.pathname === '/projects' && qId) {
      setActiveProjectIdSession(qId)
      setSessionProjectId(qId)
    } else {
      setSessionProjectId(getActiveProjectIdSession())
    }
  }, [location.pathname, location.search])

  const { data: health } = useQuery({
    queryKey: ['health'],
    queryFn: api.getHealth,
    refetchInterval: 20000,
  })

  const ffmpegReady = Boolean(health?.tools?.ffmpeg?.available)
  const geminiReady = Boolean(health?.providers?.gemini?.configured)
  const localTts = health?.providers?.local_tts

  return (
    <div className="flex min-h-screen bg-[#0B0C10] text-slate-100">
      <aside className="sticky top-0 flex h-screen w-64 shrink-0 flex-col border-r border-[#232734] bg-[#0E1016]">
        <div className="flex items-center gap-3 border-b border-[#232734] px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#315EFB] font-bold text-white shadow-sm">
            VD
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-white">VietDub AI</div>
            <div className="text-[11px] text-slate-400">Phụ đề &amp; Dịch thuật AI</div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const targetTo =
              sessionProjectId && item.to === '/projects'
                ? `/projects?id=${encodeURIComponent(sessionProjectId)}`
                : sessionProjectId && (item.to === '/editor' || item.to === '/dubbing')
                ? `${item.to}/${sessionProjectId}`
                : item.to
            return (
              <NavLink
                key={item.to}
                to={targetTo}
                end={item.end}
                className={({ isActive }) => {
                  const isSectionActive =
                    isActive ||
                    (item.to === '/editor' && location.pathname.startsWith('/editor')) ||
                    (item.to === '/dubbing' && location.pathname.startsWith('/dubbing')) ||
                    (item.to === '/projects' && location.pathname.startsWith('/projects'))
                  return cn(
                    'flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors',
                    isSectionActive
                      ? 'bg-[#315EFB]/15 text-white border border-[#315EFB]/35'
                      : 'text-slate-400 hover:bg-[#161922] hover:text-slate-100 border border-transparent'
                  )
                }}
              >
                <Icon className="h-4 w-4 shrink-0 text-[#7BA0FF]" />
                <span className="truncate">{item.label}</span>
              </NavLink>
            )
          })}
        </nav>

        <div className="space-y-2 border-t border-[#232734] p-4 text-xs">
          <div className="flex items-center gap-1.5 font-medium text-slate-300">
            <ShieldCheck className="h-3.5 w-3.5 text-[#315EFB]" />
            <span>Trạng thái hệ thống</span>
          </div>
          <div className="space-y-1.5 text-[11px] text-slate-400">
            <div className="flex items-center justify-between">
              <span>FFmpeg / FFprobe</span>
              <span className={ffmpegReady ? 'text-emerald-400' : 'text-rose-400'}>
                {ffmpegReady ? 'Sẵn sàng' : 'Chưa tìm thấy'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span>Gemini API Key</span>
              <span className={geminiReady ? 'text-emerald-400' : 'text-amber-400'}>
                {geminiReady ? 'Đã cấu hình' : 'Chưa nhập'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span>Local TTS Worker</span>
              <span className={localTts?.installed ? 'text-emerald-400' : 'text-slate-400'}>
                {localTts?.state || (localTts?.installed ? 'STOPPED' : 'Chưa cài')}
              </span>
            </div>
          </div>
          <div className="rounded-md border border-[#232734] bg-[#12141B] px-2.5 py-2 text-[11px] leading-relaxed text-slate-400">
            Lồng tiếng 100% Local ONNX CPU (không tốn quota cloud).
          </div>
        </div>
      </aside>

      <main className="min-w-0 flex-1 overflow-x-hidden">
        <Outlet />
      </main>
    </div>
  )
}
