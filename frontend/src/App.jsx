import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  deleteCollection,
  errorMessage,
  getCollections,
  getDocuments,
  healthCheck,
  queryRAG,
} from './api/client'
import Sidebar from './components/Sidebar'
import ChatPanel from './components/ChatPanel'
import EvidencePanel from './components/EvidencePanel'
import UploadDialog from './components/UploadDialog'
import Welcome from './components/Welcome'

const CHATS_KEY = 'raa.chats.v1'

const loadChats = () => {
  try {
    return JSON.parse(localStorage.getItem(CHATS_KEY)) || {}
  } catch {
    return {}
  }
}

export default function App() {
  const [collections, setCollections] = useState([])
  const [selected, setSelected] = useState('')
  const [documents, setDocuments] = useState([])
  const [health, setHealth] = useState({ state: 'checking' })
  const [loading, setLoading] = useState(true)

  const [chats, setChats] = useState(loadChats)
  const [pending, setPending] = useState(null) // collection currently waiting on an answer
  const [topK, setTopK] = useState(5)

  const [focus, setFocus] = useState({ message: null, source: null })
  const [upload, setUpload] = useState({ open: false, collection: '' })
  const [navOpen, setNavOpen] = useState(false)

  const [dark, setDark] = useState(() => document.documentElement.classList.contains('dark'))

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    try {
      localStorage.setItem('theme', dark ? 'dark' : 'light')
    } catch {}
  }, [dark])

  useEffect(() => {
    try {
      localStorage.setItem(CHATS_KEY, JSON.stringify(chats))
    } catch {}
  }, [chats])

  const refresh = useCallback(async (prefer) => {
    try {
      const [cols, h] = await Promise.all([getCollections(), healthCheck()])
      const list = cols.data.collections
      setCollections(list)
      setHealth({ state: 'online', llm: h.data.llm_configured })
      setSelected((cur) => {
        if (prefer && list.includes(prefer)) return prefer
        if (cur && list.includes(cur)) return cur
        return list[0] || ''
      })
    } catch (err) {
      setHealth({ state: 'offline', message: errorMessage(err) })
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  const loadDocuments = useCallback(async (name) => {
    if (!name) return setDocuments([])
    try {
      const res = await getDocuments(name)
      setDocuments(res.data.documents)
    } catch {
      setDocuments([])
    }
  }, [])

  useEffect(() => {
    loadDocuments(selected)
    setFocus({ message: null, source: null })
  }, [selected, loadDocuments])

  const messages = useMemo(() => chats[selected] || [], [chats, selected])

  const appendMessage = (collection, msg) =>
    setChats((prev) => ({ ...prev, [collection]: [...(prev[collection] || []), msg] }))

  const ask = async (question) => {
    const collection = selected
    if (!question.trim() || pending) return
    appendMessage(collection, { role: 'user', content: question, at: Date.now() })
    setPending(collection)
    try {
      const res = await queryRAG({ question, collection, top_k: topK })
      appendMessage(collection, {
        role: 'assistant',
        content: res.data.answer,
        sources: res.data.sources,
        at: Date.now(),
      })
      setFocus({ message: null, source: null })
    } catch (err) {
      appendMessage(collection, {
        role: 'assistant',
        error: true,
        content: errorMessage(err, 'The question could not be answered.'),
        sources: [],
        at: Date.now(),
      })
    } finally {
      setPending(null)
    }
  }

  const clearChat = () =>
    setChats((prev) => {
      const next = { ...prev }
      delete next[selected]
      return next
    })

  const removeCollection = async (name) => {
    if (!window.confirm(`Delete collection “${name}” and all of its indexed PDFs?`)) return
    try {
      await deleteCollection(name)
      setChats((prev) => {
        const next = { ...prev }
        delete next[name]
        return next
      })
      if (selected === name) setSelected('')
      refresh()
    } catch (err) {
      alert(errorMessage(err, 'Delete failed'))
    }
  }

  const onUploaded = (collection) => {
    setUpload({ open: false, collection: '' })
    refresh(collection)
    if (collection === selected) loadDocuments(collection)
  }

  // Which answer's sources are shown in the evidence panel: the focused one, else the latest.
  const evidenceIndex = useMemo(() => {
    if (focus.message != null && messages[focus.message]?.sources) return focus.message
    for (let i = messages.length - 1; i >= 0; i--)
      if (messages[i].role === 'assistant' && messages[i].sources?.length) return i
    return null
  }, [focus.message, messages])

  const showSource = (messageIndex, sourceIndex) =>
    setFocus({ message: messageIndex, source: sourceIndex })

  return (
    <div className="flex h-full overflow-hidden">
      <Sidebar
        open={navOpen}
        onClose={() => setNavOpen(false)}
        collections={collections}
        selected={selected}
        onSelect={(c) => {
          setSelected(c)
          setNavOpen(false)
        }}
        onDelete={removeCollection}
        onUpload={() => setUpload({ open: true, collection: '' })}
        onRefresh={() => refresh()}
        health={health}
        dark={dark}
        onToggleTheme={() => setDark((d) => !d)}
        chats={chats}
      />

      <main className="flex min-w-0 flex-1">
        {selected ? (
          <>
            <ChatPanel
              collection={selected}
              documents={documents}
              messages={messages}
              pending={pending === selected}
              busy={!!pending}
              topK={topK}
              onTopK={setTopK}
              onAsk={ask}
              onClear={clearChat}
              onAddPdf={() => setUpload({ open: true, collection: selected })}
              onOpenNav={() => setNavOpen(true)}
              onShowSource={showSource}
              evidenceIndex={evidenceIndex}
              llmReady={health.llm !== false}
            />
            <EvidencePanel
              message={evidenceIndex != null ? messages[evidenceIndex] : null}
              messageIndex={evidenceIndex}
              activeSource={focus.message === evidenceIndex ? focus.source : null}
              onSelect={showSource}
            />
          </>
        ) : (
          <Welcome
            loading={loading}
            health={health}
            hasCollections={collections.length > 0}
            onUpload={() => setUpload({ open: true, collection: '' })}
            onRetry={() => refresh()}
            onOpenNav={() => setNavOpen(true)}
          />
        )}
      </main>

      {upload.open && (
        <UploadDialog
          collections={collections}
          initialCollection={upload.collection}
          onClose={() => setUpload({ open: false, collection: '' })}
          onUploaded={onUploaded}
        />
      )}
    </div>
  )
}
