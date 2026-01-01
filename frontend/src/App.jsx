import { useState } from 'react'
import ChatInterface from './components/ChatInterface'
import DocumentUpload from './components/DocumentUpload'

function App() {
  const [uploaded, setUploaded] = useState(false)

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100">
      <div className="container mx-auto px-4 py-8">
        <header className="text-center mb-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">
            AI Document Search
          </h1>
          <p className="text-gray-600">
            Upload PDFs and chat with your documents using AI
          </p>
        </header>

        <div className="max-w-4xl mx-auto">
          {!uploaded ? (
            <DocumentUpload onUploadSuccess={() => setUploaded(true)} />
          ) : (
            <ChatInterface />
          )}
        </div>
      </div>
    </div>
  )
}

export default App

