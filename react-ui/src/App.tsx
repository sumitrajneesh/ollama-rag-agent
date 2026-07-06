import { useState, type FormEvent } from 'react'
import './App.css'

const API_URL = 'http://localhost:8000/api/chat'

type Message = {
  role: 'user' | 'assistant'
  content: string
}

function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function sendMessage(e: FormEvent) {
    e.preventDefault()
    const question = input.trim()
    if (!question || loading) return

    setMessages((prev) => [...prev, { role: 'user', content: question }])
    setInput('')
    setLoading(true)
    setError(null)

    try {
      const res = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      })
      if (!res.ok) throw new Error(`Request failed: ${res.status}`)
      const data = await res.json()
      setMessages((prev) => [...prev, { role: 'assistant', content: data.answer }])
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Something went wrong talking to the agent.',
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="chat-app">
      <header>
        <h1>Pharmacy RAG Agent</h1>
        <p>Ask about stock levels, SOPs, or drug info.</p>
      </header>

      <div className="messages">
        {messages.length === 0 && (
          <p className="empty">Try: "How much Paracetamol 500mg do we have in stock?"</p>
        )}
        {messages.map((m, i) => (
          <div key={i} className={`bubble ${m.role}`}>
            <span className="label">{m.role === 'user' ? 'You' : 'Agent'}</span>
            <p>{m.content}</p>
          </div>
        ))}
        {loading && <div className="bubble assistant loading">Thinking...</div>}
      </div>

      {error && <div className="error">{error}</div>}

      <form className="composer" onSubmit={sendMessage}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question..."
          disabled={loading}
        />
        <button type="submit" disabled={loading || !input.trim()}>
          Send
        </button>
      </form>
    </div>
  )
}

export default App
