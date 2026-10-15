import axios from 'axios'

const API = axios.create({
  baseURL: import.meta.env.VITE_API_URL || '/api',
})

export const ingestPDF = (collection, file, onProgress) => {
  const fd = new FormData()
  fd.append('file', file)
  return API.post(`/ingest?collection=${encodeURIComponent(collection)}`, fd, {
    onUploadProgress: (e) => onProgress?.(e.total ? e.loaded / e.total : 0),
  })
}

export const queryRAG = (data) => API.post('/query', data)

export const getCollections = () => API.get('/collections')

export const getDocuments = (name) =>
  API.get(`/collection/${encodeURIComponent(name)}/documents`)

export const deleteCollection = (name) =>
  API.delete(`/collection/${encodeURIComponent(name)}`)

export const healthCheck = () => API.get('/health')

export const errorMessage = (err, fallback = 'Something went wrong') => {
  const detail = err?.response?.data?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join('; ')
  if (err?.code === 'ERR_NETWORK') return 'Cannot reach the backend. Is it running on port 8000?'
  return fallback
}
