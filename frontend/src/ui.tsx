import { Component, useId, useRef, type ButtonHTMLAttributes, type PropsWithChildren, type ReactNode } from 'react'
import { AlertCircle, ChevronRight } from 'lucide-react'
export function Button({ className = '', variant = '', ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: 'primary' | 'quiet' | '' }) {
  return <button className={`button ${variant} ${className}`} {...props} />
}
export function Panel({ title, aside, children, className = '' }: PropsWithChildren<{ title: string; aside?: ReactNode; className?: string }>) {
  return <section className={`panel ${className}`}><div className="panel-heading"><h2>{title}</h2>{aside}</div>{children}</section>
}
export function Status({ children, tone = 'neutral' }: PropsWithChildren<{ tone?: 'neutral' | 'good' | 'warning' | 'bad' }>) {
  return <span className={`status ${tone}`}><span aria-hidden="true" />{children}</span>
}
export function Notice({ children, error = false }: PropsWithChildren<{ error?: boolean }>) {
  return <div className={`notice ${error ? 'error' : ''}`} role={error ? 'alert' : 'status'}><AlertCircle size={16} aria-hidden="true"/><div>{children}</div></div>
}
export function Empty({ title, children }: PropsWithChildren<{ title: string }>) {
  return <div className="empty"><div className="empty-mark"><ChevronRight size={24}/></div><h3>{title}</h3><p>{children}</p></div>
}
export function Field({ label, children }: PropsWithChildren<{ label: string }>) { return <label className="field"><span>{label}</span>{children}</label> }
export function Dialog({ title, children }: PropsWithChildren<{ title: string }>) {
  const ref = useRef<HTMLDialogElement>(null);const id = useId()
  return <><Button onClick={() => ref.current?.showModal()}>{title}</Button><dialog ref={ref} aria-labelledby={id}><div className="panel-heading"><h2 id={id}>{title}</h2><Button onClick={() => ref.current?.close()} aria-label="Close dialog">Close</Button></div><div className="prose">{children}</div></dialog></>
}
export class ErrorBoundary extends Component<PropsWithChildren<{ fallback?: ReactNode }>, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() { return this.state.failed ? this.props.fallback ?? <Notice error>Display unavailable. Reload the page to recover; backend mission state is unaffected.</Notice> : this.props.children }
}
