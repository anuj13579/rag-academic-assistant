// The backend prompt makes the model cite as "[DocName, Chunk N]".
// We turn those into markdown links with a "#cite:" href so the
// renderer can swap them for clickable pills tied to a source card.
const CITATION = /\[([^[\]]+?),\s*Chunk\s*(\d+)\]/gi

export function linkCitations(text) {
  return text.replace(CITATION, (_, doc, chunk) => {
    const encoded = encodeURIComponent(doc.trim()).replace(/\(/g, '%28').replace(/\)/g, '%29')
    const href = `#cite:${encoded}:${chunk}`
    return `[${chunk}](${href})`
  })
}

export function parseCiteHref(href) {
  if (!href?.startsWith('#cite:')) return null
  const rest = href.slice(6)
  const i = rest.lastIndexOf(':')
  return { doc: decodeURIComponent(rest.slice(0, i)), chunk: Number(rest.slice(i + 1)) }
}

export function findSourceIndex(sources, { doc, chunk }) {
  return (sources || []).findIndex(
    (s) => s.metadata?.doc_name === doc && Number(s.metadata?.chunk_index) === chunk
  )
}

// Turn free text into a valid Chroma collection name.
export function slugify(name) {
  return name
    .trim()
    .toLowerCase()
    .replace(/\.pdf$/i, '')
    .replace(/[^a-z0-9._-]+/g, '-')
    .replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, '')
    .slice(0, 63)
}
