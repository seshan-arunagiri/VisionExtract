import { useState, useEffect, useRef } from "react";
import axios from "axios";
import "./App.css";

/* ── Particle canvas background ── */
function ParticleCanvas() {
  const canvasRef = useRef(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    let W = canvas.width  = window.innerWidth;
    let H = canvas.height = window.innerHeight;
    const resize = () => { W = canvas.width = window.innerWidth; H = canvas.height = window.innerHeight; };
    window.addEventListener("resize", resize);

    const DOTS = Array.from({ length: 55 }, () => ({
      x: Math.random() * W, y: Math.random() * H,
      vx: (Math.random() - 0.5) * 0.28,
      vy: (Math.random() - 0.5) * 0.28,
      r: Math.random() * 1.4 + 0.4,
    }));

    let raf;
    const draw = () => {
      ctx.clearRect(0, 0, W, H);
      for (let i = 0; i < DOTS.length; i++) {
        const d = DOTS[i];
        d.x += d.vx; d.y += d.vy;
        if (d.x < 0 || d.x > W) d.vx *= -1;
        if (d.y < 0 || d.y > H) d.vy *= -1;
        ctx.beginPath();
        ctx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(91,94,244,0.55)";
        ctx.fill();
        for (let j = i + 1; j < DOTS.length; j++) {
          const b = DOTS[j];
          const dx = d.x - b.x, dy = d.y - b.y;
          const dist = Math.sqrt(dx*dx + dy*dy);
          if (dist < 130) {
            ctx.beginPath();
            ctx.moveTo(d.x, d.y); ctx.lineTo(b.x, b.y);
            ctx.strokeStyle = `rgba(91,94,244,${0.13 * (1 - dist/130)})`;
            ctx.lineWidth = 0.5;
            ctx.stroke();
          }
        }
      }
      raf = requestAnimationFrame(draw);
    };
    draw();
    return () => { window.removeEventListener("resize", resize); cancelAnimationFrame(raf); };
  }, []);
  return <canvas ref={canvasRef} className="particle-canvas" />;
}

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview]           = useState(null);
  const [result, setResult]             = useState(null);
  const [persons, setPersons]           = useState(null);
  const [loading, setLoading]           = useState(false);
  const [error, setError]               = useState(null);
  const [dragOver, setDragOver]         = useState(false);
  const [mode, setMode]                 = useState("smart");
  const [page, setPage]                 = useState("home");
  const [detectedType, setDetectedType] = useState(null);
  const [mounted, setMounted]           = useState(false);

  useEffect(() => { setMounted(true); }, []);

  const nav = (p) => {
    setPage(p);
    setTimeout(() => window.scrollTo({ top: 0, behavior: "instant" }), 0);
  };

  const handleFile = (file) => {
    if (!file) return;
    setSelectedFile(file);
    setPreview(URL.createObjectURL(file));
    setResult(null); setPersons(null);
    setError(null); setDetectedType(null);
  };

  const handleDrop = (e) => {
    e.preventDefault(); setDragOver(false);
    handleFile(e.dataTransfer.files[0]);
  };

  const handleExtract = async () => {
    if (!selectedFile) return;
    setLoading(true); setError(null);
    setResult(null); setPersons(null); setDetectedType(null);
    const formData = new FormData();
    formData.append("image", selectedFile);
    try {
      if (mode === "smart") {
        const response = await axios.post("http://localhost:5000/smart-extract", formData);
        const data = response.data;
        setDetectedType(data);
        if (data.type === "single_person" || data.type === "object") {
          setResult(`http://localhost:5000${data.url}`); setPersons(null);
        } else if (data.type === "multi_person") {
          setResult(`http://localhost:5000${data.zip_url}`);
          setPersons({ count: data.persons_count, combined: `http://localhost:5000${data.combined_url}`, zip: `http://localhost:5000${data.zip_url}` });
        }
      } else if (mode === "single") {
        const response = await axios.post("http://localhost:5000/extract", formData, { responseType: "blob" });
        setResult(URL.createObjectURL(response.data));
      } else {
        const response = await axios.post("http://localhost:5000/extract-persons", formData);
        const data = response.data;
        setResult(`http://localhost:5000${data.zip_url}`);
        setPersons({ count: data.persons_count, combined: `http://localhost:5000${data.combined_url}`, zip: `http://localhost:5000${data.zip_url}` });
      }
    } catch (err) {
      setError("Something went wrong. Make sure the backend is running.");
    } finally { setLoading(false); }
  };

  return (
    <div className={`app ${mounted ? "mounted" : ""}`}>
      <ParticleCanvas />
      <div className="grid-bg" />
      <div className="glow-orb glow-1" />
      <div className="glow-orb glow-2" />
      <div className="glow-orb glow-3" />

      {/* NAVBAR */}
      <nav className="navbar">
        <div className="nav-logo" onClick={() => nav("home")}>
          <img src="/logo.png" alt="VisionExtract" className="nav-logo-img" />
          <span className="nav-brand">VisionExtract</span>
        </div>
        <div className="nav-links">
          {[["home","Home"],["app","Try It"],["about","About"]].map(([p,label]) => (
            <button key={p} className={`nav-link ${page===p?"active":""}`} onClick={() => nav(p)}>
              {label}
            </button>
          ))}
        </div>
      </nav>

      {/* ── HOME PAGE ── */}
      {page === "home" && (
        <div className="home-page">
          <section className="hero">
            <div className="hero-badge">
              <span className="badge-dot" />
              Infosys Spring Project 2026
            </div>
            <h1 className="hero-title">
              Extract Any Subject<br />
              <span className="gradient-text">Instantly & Accurately</span>
            </h1>
            <p className="hero-subtitle">
              VisionExtract is a deep learning system that isolates subjects from images
              using a custom-trained ResNet34 U-Net model. Trained on 118,000 COCO images
              over 20 epochs, achieving 91.85% pixel accuracy — built end-to-end from scratch.
            </p>
            <div className="hero-buttons">
              <button className="btn-primary" onClick={() => nav("app")}>Try VisionExtract</button>
              <button className="btn-secondary" onClick={() => nav("about")}>Learn More</button>
            </div>
          </section>

          <section className="stats-section">
            {[
              { n:"0.72",   l:"IoU Score",      s:"Intersection over Union" },
              { n:"0.81",   l:"Dice Score",      s:"Segmentation overlap" },
              { n:"91.85%", l:"Pixel Accuracy",  s:"Per-pixel correctness" },
              { n:"118K",   l:"Training Images", s:"COCO 2017 dataset" },
            ].map(s => (
              <div className="stat-card" key={s.l}>
                <span className="stat-number">{s.n}</span>
                <span className="stat-label">{s.l}</span>
                <span className="stat-sub">{s.s}</span>
              </div>
            ))}
          </section>

          <section className="features-section">
            <div className="section-header">
              <span className="section-tag">CAPABILITIES</span>
              <h2 className="section-title">What VisionExtract Can Do</h2>
            </div>
            <div className="features-grid">
              {[
                { num:"01", title:"Smart Auto Detection",     body:"The system automatically identifies the type of uploaded image and routes it to the most suitable model — no manual mode selection needed." },
                { num:"02", title:"Single Subject Isolation",  body:"Upload any portrait or object and the ResNet34 U-Net model generates a precise binary segmentation mask with clean pixel-level edges." },
                { num:"03", title:"Multi-Person Extraction",   body:"For group photos, instance segmentation detects each individual separately, saving every person as their own isolated and cropped image file." },
                { num:"04", title:"Logo & Object Removal",    body:"Logos, products, animals, and objects are processed using a dedicated background removal model optimized for non-person subjects." },
              ].map(f => (
                <div className="feature-card" key={f.num}>
                  <span className="feature-num">{f.num}</span>
                  <h3>{f.title}</h3>
                  <p>{f.body}</p>
                </div>
              ))}
            </div>
          </section>

          <section className="pipeline-section">
            <div className="section-header">
              <span className="section-tag">ARCHITECTURE</span>
              <h2 className="section-title">Model Pipeline</h2>
            </div>
            <div className="pipeline">
              {[
                { label:"Input Image",     detail:"JPG / PNG" },
                { label:"Auto Detect",     detail:"Image classifier" },
                { label:"Model Router",    detail:"Smart routing" },
                { label:"Segmentation",    detail:"ResNet34 / REMBG" },
                { label:"Sigmoid Mask",    detail:"Threshold 0.5" },
                { label:"Isolated Output", detail:"PNG / ZIP export" },
              ].map((step, i) => (
                <div key={step.label} className="pipeline-step">
                  <div className="pipeline-box">
                    <span className="pipeline-idx">{String(i+1).padStart(2,"0")}</span>
                    <span className="pipeline-label">{step.label}</span>
                    <span className="pipeline-detail">{step.detail}</span>
                  </div>
                  {i < 5 && <div className="pipeline-arrow">▶</div>}
                </div>
              ))}
            </div>
          </section>

          <section className="how-section">
            <div className="section-header">
              <span className="section-tag">WORKFLOW</span>
              <h2 className="section-title">How It Works</h2>
            </div>
            <div className="steps-row">
              {[
                { n:"1", t:"Upload Image",   d:"Drag & drop or browse any JPG or PNG image from your device" },
                { n:"2", t:"Auto Detection", d:"System detects image type and selects the best model automatically" },
                { n:"3", t:"AI Inference",   d:"ResNet34 U-Net or dedicated model generates pixel-level mask" },
                { n:"4", t:"Download",       d:"Get your isolated subject as PNG or ZIP instantly" },
              ].map((s, i) => (
                <div key={s.n} className="step-wrapper">
                  <div className="step">
                    <div className="step-num">{s.n}</div>
                    <h4>{s.t}</h4>
                    <p>{s.d}</p>
                  </div>
                  {i < 3 && <div className="step-connector" />}
                </div>
              ))}
            </div>
          </section>

          <section className="tech-section">
            <div className="section-header">
              <span className="section-tag">TECH STACK</span>
              <h2 className="section-title">Built With</h2>
            </div>
            <div className="tech-grid">
              {[
                { name:"PyTorch",               desc:"Deep learning framework for model training, loss computation, and GPU-accelerated inference pipeline." },
                { name:"ResNet34 U-Net",          desc:"Encoder-decoder segmentation model. Pretrained ResNet34 encoder with U-Net decoder, trained on COCO 2017." },
                { name:"Instance Segmentation",   desc:"Used for multi-person mode — detects and masks each individual separately in group photos." },
                { name:"Flask REST API",           desc:"Python backend with /extract, /extract-persons, and /smart-extract endpoints. Models loaded once at startup." },
                { name:"React.js",               desc:"Frontend web app with drag-and-drop upload, smart mode switching, live result preview, and PNG/ZIP download." },
                { name:"COCO 2017 Dataset",        desc:"118,000 image training dataset with pixel-level instance annotations used to train and validate the model." },
              ].map(t => (
                <div className="tech-card" key={t.name}>
                  <div className="tech-accent" />
                  <span className="tech-name">{t.name}</span>
                  <span className="tech-desc">{t.desc}</span>
                </div>
              ))}
            </div>
          </section>

          <section className="metrics-section">
            <div className="section-header">
              <span className="section-tag">PERFORMANCE</span>
              <h2 className="section-title">Model Metrics</h2>
            </div>
            <div className="metrics-grid">
              {[
                { name:"IoU Score",      val:"0.72",    pct:72 },
                { name:"Dice Score",     val:"0.81",    pct:81 },
                { name:"Pixel Accuracy", val:"91.85%",  pct:91.85 },
                { name:"Training Epochs",val:"20 / 20", pct:100 },
              ].map(m => (
                <div className="metric-bar-card" key={m.name}>
                  <div className="metric-row">
                    <span className="metric-name">{m.name}</span>
                    <span className="metric-val">{m.val}</span>
                  </div>
                  <div className="bar-track">
                    <div className="bar-fill" style={{width:`${m.pct}%`}} />
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="cta-section">
            <div className="cta-inner">
              <div className="cta-glow" />
              <h2>Ready to Try It?</h2>
              <p>Upload your image and see the AI segmentation system in action.</p>
              <button className="btn-primary large" onClick={() => nav("app")}>
                Launch VisionExtract
              </button>
            </div>
          </section>
        </div>
      )}

      {/* ── APP PAGE ── */}
      {page === "app" && (
        <div className="app-page">
          <div className="app-header">
            <h1 className="gradient-text">VisionExtract</h1>
            <p className="tagline">AI-Powered Subject Isolation</p>
          </div>
          <div className="mode-selector">
            {[["smart","Auto Detect"],["single","Single Subject"],["multi","Multi-Person"]].map(([m,label]) => (
              <button key={m} className={`mode-btn ${mode===m?"active":""}`}
                onClick={() => { setMode(m); setResult(null); setPersons(null); setDetectedType(null); }}>
                {label}
              </button>
            ))}
          </div>
          <p className="mode-desc">
            {mode==="smart"  ? "Automatically detects image type and routes to the best model"
            :mode==="single" ? "Isolates the main subject using the ResNet34 U-Net segmentation model"
            :                  "Detects and extracts each person individually from group photos"}
          </p>
          <div className="upload-section">
            <div className={`dropzone ${dragOver?"drag-over":""}`}
              onDrop={handleDrop}
              onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onClick={() => document.getElementById("fileInput").click()}
            >
              {preview ? (
                <img src={preview} alt="preview" className="preview-img" />
              ) : (
                <div className="drop-placeholder">
                  <div className="drop-cross">+</div>
                  <p>Drag & drop an image here</p>
                  <p className="drop-sub">JPG, PNG supported · Any size</p>
                </div>
              )}
            </div>
            <input id="fileInput" type="file" accept="image/*"
              style={{display:"none"}} onChange={(e) => handleFile(e.target.files[0])} />
          </div>
          {selectedFile && (
            <button className={`extract-btn ${loading?"loading":""}`}
              onClick={handleExtract} disabled={loading}>
              {loading ? "Processing..." : mode==="smart" ? "Auto Extract" : mode==="single" ? "Extract Subject" : "Extract All Persons"}
            </button>
          )}
          {error && <p className="error">{error}</p>}
          {detectedType && (
            <div className="detection-badge">
              <span>Detected: <strong>{detectedType.type?.replace(/_/g," ")}</strong></span>
              <span>Model: <strong>{detectedType.model}</strong></span>
            </div>
          )}
          {result && (mode==="single" || (mode==="smart" && detectedType?.type !== "multi_person")) && (
            <div className="result-section">
              <h2 className="result-title">Subject Isolated</h2>
              <div className="result-grid">
                <div className="result-card">
                  <p className="card-label">Original</p>
                  <img src={preview} alt="original" className="result-img" />
                </div>
                <div className="result-card">
                  <p className="card-label">Isolated Subject</p>
                  <img src={result} alt="result" className="result-img dark-bg" />
                </div>
              </div>
              <button className="download-btn" onClick={() => {
                const a = document.createElement("a"); a.href = result;
                a.download = "isolated_subject.png"; a.click();
              }}>Download Result</button>
            </div>
          )}
          {result && persons && (
            <div className="result-section">
              <h2 className="result-title">{persons.count} Person(s) Extracted</h2>
              <div className="result-grid">
                <div className="result-card">
                  <p className="card-label">Original</p>
                  <img src={preview} alt="original" className="result-img" />
                </div>
                <div className="result-card">
                  <p className="card-label">All Persons Combined</p>
                  <img src={persons.combined} alt="combined" className="result-img dark-bg" />
                </div>
              </div>
              <div className="button-row">
                <button className="download-btn" onClick={() => {
                  const a = document.createElement("a"); a.href = persons.combined;
                  a.download = "combined.png"; a.click();
                }}>Download Combined PNG</button>
                <button className="download-btn" onClick={() => {
                  const a = document.createElement("a"); a.href = persons.zip;
                  a.download = "extracted_persons.zip"; a.click();
                }}>Download ZIP</button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── ABOUT PAGE ── */}
      {page === "about" && (
        <div className="about-page">
          <section className="about-hero">
            <span className="section-tag">ABOUT THE PROJECT</span>
            <h1 className="about-title">VisionExtract</h1>
            <p className="about-lead">
              An end-to-end AI image segmentation system built from scratch for the Infosys Spring Project 2026.
            </p>
          </section>

          <section className="about-section">
            <div className="about-card">
              <p>VisionExtract is an image segmentation system developed as part of the <strong>Infosys Spring Project</strong>. The goal was to build a complete AI pipeline from scratch — from data preprocessing to a deployed web application — that automatically isolates subjects from any image.</p>
              <p>The segmentation model is a <strong>ResNet34 U-Net</strong> architecture built using segmentation-models-pytorch. The ResNet34 encoder was pretrained on ImageNet and fine-tuned on the <strong>COCO 2017 dataset</strong> with 118,000 images. Training ran for 20 epochs on Google Colab T4 GPU, achieving a final <strong>IoU of 0.72</strong> and <strong>pixel accuracy of 91.85%</strong>.</p>
              <p>The system includes a smart auto-detection layer that identifies image type and routes to the correct model. Served via <strong>Flask REST API</strong> with a <strong>React.js</strong> frontend with drag-and-drop upload, live results, and ZIP export.</p>
            </div>
          </section>

          <section className="about-stats">
            <div className="section-header">
              <span className="section-tag">HIGHLIGHTS</span>
              <h2 className="section-title">Project Highlights</h2>
            </div>
            <div className="highlights-grid">
              {[
                "Custom U-Net architecture trained from scratch on COCO 2017",
                "Upgraded to pretrained ResNet34 encoder — IoU improved from 0.58 to 0.72",
                "Trained on Google Colab T4 GPU across 20 epochs",
                "Smart auto-detection routes each image to the correct model",
                "Multi-person mode isolates each individual with ZIP export",
                "Full-stack deployment with Flask REST API and React frontend",
              ].map(item => (
                <div className="highlight-item" key={item}>
                  <span className="hi">▸</span>
                  <span>{item}</span>
                </div>
              ))}
            </div>
          </section>

          <section className="creator-section">
            <div className="section-header">
              <span className="section-tag">CREATOR</span>
              <h2 className="section-title">About the Developer</h2>
            </div>
            <div className="creator-card">
              <div className="creator-avatar">S</div>
              <div className="creator-info">
                <h3 className="creator-name">Seshan</h3>
                <p className="creator-role">IT Student · AI/ML Developer</p>
                <p className="creator-bio">
                  VisionExtract was designed and built end-to-end — environment setup,
                  dataset preprocessing, model architecture, training on Google Colab,
                  evaluation metrics, inference pipeline, Flask backend, and React frontend.
                  Every component written from scratch as part of the Infosys Spring Project
                  to demonstrate real-world AI engineering skills.
                </p>
                <a href="https://portfolio-flax-theta-25.vercel.app/"
                  target="_blank" rel="noreferrer" className="portfolio-link">
                  View Portfolio →
                </a>
                <div className="infosys-badge">
                  <div className="infosys-logo">
                    <span className="infosys-text">infosys</span>
                    <span className="infosys-dot">●</span>
                  </div>
                  <div className="infosys-info">
                    <span className="infosys-label">SUBMITTED AS PART OF</span>
                    <span className="infosys-project">Infosys Spring Project 2026</span>
                  </div>
                </div>
              </div>
            </div>
          </section>
        </div>
      )}

      <footer className="footer">
        <p>
          VisionExtract — ResNet34 U-Net (IoU: 0.72) | Accuracy: 91.85% | Built by{" "}
          <a href="https://portfolio-flax-theta-25.vercel.app/"
            target="_blank" rel="noreferrer" className="footer-link">Seshan</a>
          {" "}· Infosys Spring Project 2026
        </p>
      </footer>
    </div>
  );
}