import React from 'react'
import { cn } from '../../lib/utils'

export function Card({ className, children, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        'rounded-xl border border-[#232734] bg-[#12141B] text-slate-100 shadow-sm',
        className
      )}
      {...props}
    >
      {children}
    </div>
  )
}

export function CardHeader({ className, children }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn('px-5 py-4 border-b border-[#232734]', className)}>{children}</div>
}

export function CardTitle({ className, children }: React.HTMLAttributes<HTMLHeadingElement>) {
  return <h3 className={cn('text-sm font-semibold tracking-tight text-white', className)}>{children}</h3>
}

export function CardContent({ className, children }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn('p-5', className)}>{children}</div>
}

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger' | 'outline'
  size?: 'sm' | 'md' | 'lg'
}

export function Button({
  variant = 'primary',
  size = 'md',
  className,
  disabled,
  children,
  ...props
}: ButtonProps) {
  const base =
    'inline-flex items-center justify-center gap-2 rounded-lg font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-[#315EFB]/60 disabled:opacity-50 disabled:pointer-events-none'
  const variants: Record<string, string> = {
    primary: 'bg-[#315EFB] hover:bg-[#446EFF] text-white shadow-sm',
    secondary: 'bg-[#1A1E29] hover:bg-[#232836] text-slate-100 border border-[#2A3040]',
    outline: 'bg-transparent hover:bg-[#171A23] text-slate-200 border border-[#2A3040]',
    ghost: 'bg-transparent hover:bg-[#171A23] text-slate-300',
    danger: 'bg-rose-600/90 hover:bg-rose-600 text-white',
  }
  const sizes: Record<string, string> = {
    sm: 'h-8 px-3 text-xs',
    md: 'h-9 px-4 text-sm',
    lg: 'h-10 px-5 text-sm',
  }
  return (
    <button className={cn(base, variants[variant], sizes[size], className)} disabled={disabled} {...props}>
      {children}
    </button>
  )
}

interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: 'neutral' | 'accent' | 'success' | 'warning' | 'danger'
}

export function Badge({ tone = 'neutral', className, children, ...props }: BadgeProps) {
  const tones: Record<string, string> = {
    neutral: 'bg-[#1B1F2A] text-slate-300 border-[#2A3040]',
    accent: 'bg-[#315EFB]/15 text-[#7BA0FF] border-[#315EFB]/35',
    success: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
    warning: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
    danger: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  }
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium',
        tones[tone],
        className
      )}
      {...props}
    >
      {children}
    </span>
  )
}

export function Input({ className, ...props }: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        'h-9 w-full rounded-lg border border-[#2A3040] bg-[#0E1016] px-3 text-sm text-slate-100 placeholder:text-slate-500 focus:border-[#315EFB] focus:outline-none focus:ring-1 focus:ring-[#315EFB] disabled:opacity-50',
        className
      )}
      {...props}
    />
  )
}

export function Textarea({ className, ...props }: React.TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return (
    <textarea
      className={cn(
        'w-full rounded-lg border border-[#2A3040] bg-[#0E1016] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-[#315EFB] focus:outline-none focus:ring-1 focus:ring-[#315EFB] disabled:opacity-50',
        className
      )}
      {...props}
    />
  )
}

export function Select({ className, children, ...props }: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={cn(
        'h-9 w-full rounded-lg border border-[#2A3040] bg-[#0E1016] px-3 text-sm text-slate-100 focus:border-[#315EFB] focus:outline-none focus:ring-1 focus:ring-[#315EFB] disabled:opacity-50',
        className
      )}
      {...props}
    >
      {children}
    </select>
  )
}

export function Label({ className, children, ...props }: React.LabelHTMLAttributes<HTMLLabelElement>) {
  return (
    <label className={cn('block text-xs font-medium text-slate-300 mb-1.5', className)} {...props}>
      {children}
    </label>
  )
}

export function ProgressBar({ value, className }: { value: number; className?: string }) {
  const clamped = Math.min(100, Math.max(0, value || 0))
  return (
    <div className={cn('h-2 w-full overflow-hidden rounded-full bg-[#1C202B]', className)}>
      <div
        className="h-full rounded-full bg-[#315EFB] transition-all duration-300"
        style={{ width: `${clamped}%` }}
      />
    </div>
  )
}

export function Switch({
  checked,
  onChange,
  disabled,
}: {
  checked: boolean
  onChange: (next: boolean) => void
  disabled?: boolean
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={cn(
        'relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border transition-colors disabled:opacity-50',
        checked ? 'border-[#315EFB] bg-[#315EFB]' : 'border-[#2E3446] bg-[#1A1E29]'
      )}
    >
      <span
        className={cn(
          'inline-block h-3.5 w-3.5 rounded-full bg-white transition-transform',
          checked ? 'translate-x-4' : 'translate-x-0.5'
        )}
      />
    </button>
  )
}

export function Modal({
  open,
  onClose,
  title,
  children,
  maxWidth = 'max-w-xl',
}: {
  open: boolean
  onClose: () => void
  title: string
  children: React.ReactNode
  maxWidth?: string
}) {
  if (!open) return null
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className={cn('w-full rounded-xl border border-[#282D3C] bg-[#12141B] shadow-2xl', maxWidth)}>
        <div className="flex items-center justify-between border-b border-[#232734] px-5 py-4">
          <h3 className="text-base font-semibold text-white">{title}</h3>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md px-2 py-1 text-xs text-slate-400 hover:bg-[#1B1F2B] hover:text-white"
          >
            Đóng
          </button>
        </div>
        <div className="max-h-[80vh] overflow-y-auto p-5">{children}</div>
      </div>
    </div>
  )
}
