import { BrowserRouter, Routes, Route } from "react-router-dom"
import WatchSearch from "./pages/WatchSearch"

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<div>Home</div>} />
        <Route path="/search" element={<WatchSearch />} />
      </Routes>
    </BrowserRouter>
  )
}

export default App
