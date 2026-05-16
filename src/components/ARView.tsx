import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as THREE from 'three';
// @ts-expect-error - jsm examples often require manual type mapping in strict TS envs
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader';
import { HandLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { Camera, RefreshCw, Layers, Watch, Download, Upload, Box, ShieldCheck, Zap, Scissors } from 'lucide-react';
import { cn } from '@/src/lib/utils';

// Types
interface Landmark {
  x: number;
  y: number;
  z: number;
}

const WATCHES = [
  { 
    id: 'classic', 
    name: 'Vanguard II', 
    series: 'Midnight Slate', 
    price: '$12,400', 
    color: '#0F0F0F',
    specs: { movement: 'Automatic', diameter: '41mm', waterRes: '100m', material: 'Oystersteel' }
  },
  { 
    id: 'sport', 
    name: 'Apex Ghost', 
    series: 'Stealth Edition', 
    price: '$8,250', 
    color: '#1A1A1A',
    specs: { movement: 'Quartz Hi-Beat', diameter: '44mm', waterRes: '200m', material: 'Carbon Fiber' }
  },
  { 
    id: 'cube', 
    name: 'Geometric Cube', 
    series: 'Primitive Collection', 
    price: 'FREE', 
    color: '#FF3B30',
    specs: { movement: 'Rigid', diameter: 'N/A', waterRes: 'N/A', material: 'Holographic Mesh' }
  },
  { 
    id: 'tetra', 
    name: 'Apex Tetra', 
    series: 'Primitive Collection', 
    price: 'FREE', 
    color: '#34C759',
    specs: { movement: 'Rigid', diameter: 'N/A', waterRes: 'N/A', material: 'Emitter Shell' }
  },
  { 
    id: 'custom', 
    name: 'CAD Archive', 
    series: 'User Generated', 
    price: 'UPLOAD', 
    color: '#007AFF',
    specs: { movement: 'External', diameter: 'Custom', waterRes: 'N/A', material: 'GLTF / GLB' }
  }
];

export default function ARView() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const threeCanvasRef = useRef<HTMLCanvasElement>(null);
  const debugCanvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  
  const [loading, setLoading] = useState(true);
  const [statusText, setStatusText] = useState('Initializing Sensors...');
  const [error, setError] = useState<string | null>(null);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const [activeWatchId, setActiveWatchId] = useState('classic');
  const [fps, setFps] = useState(0);
  const [customModel, setCustomModel] = useState<THREE.Group | null>(null);

  const activeWatch = WATCHES.find(w => w.id === activeWatchId) || WATCHES[0];

  // Three.js refs
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const watchGroupRef = useRef<THREE.Group | null>(null);

  // Initialize MediaPipe and Three.js
  useEffect(() => {
    let landmarker: HandLandmarker;
    let renderer: THREE.WebGLRenderer;
    let animationFrameId: number;

    async function setup() {
      try {
        console.log("AR_SYSTEM: Starting initialization...");
        setLoading(true);
        setStatusText('Loading Neural Networks...');
        setError(null);

        // 1. Initialize MediaPipe
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
        );
        landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numHands: 1
        });
        landmarkerRef.current = landmarker;
        console.log("AR_SYSTEM: MediaPipe HandLandmarker ready.");

        // 2. Initialize Three.js
        setStatusText('Configuring Renderer...');
        const scene = new THREE.Scene();
        sceneRef.current = scene;

        const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
        camera.position.set(0, 0, 5);
        cameraRef.current = camera;

        if (!threeCanvasRef.current) throw new Error("3D Canvas ref missing");

        renderer = new THREE.WebGLRenderer({
          canvas: threeCanvasRef.current,
          alpha: true,
          antialias: true
        });
        renderer.setPixelRatio(window.devicePixelRatio);
        rendererRef.current = renderer;

        // Add lights
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
        scene.add(ambientLight);
        
        const spotLight = new THREE.SpotLight(0xffffff, 2);
        spotLight.position.set(5, 5, 5);
        scene.add(spotLight);

        const watchGroup = new THREE.Group();
        watchGroup.visible = false;
        scene.add(watchGroup);
        watchGroupRef.current = watchGroup;

        createWatchModel(watchGroup, activeWatchId);
        console.log("AR_SYSTEM: Three.js scene initialized.");

        // 3. Initialize Camera
        setStatusText('Syncing Optic Feed...');
        const constraints = { 
          video: { 
            width: { ideal: 1280 }, 
            height: { ideal: 720 }, 
            facingMode: "user" 
          } 
        };
        
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        console.log("AR_SYSTEM: Camera stream obtained.");

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.onloadedmetadata = () => {
            videoRef.current?.play().then(() => {
              console.log("AR_SYSTEM: Video playing, starting predict loop.");
              setLoading(false);
              animationFrameId = requestAnimationFrame(predictLoop);
            }).catch(e => {
              console.error("AR_SYSTEM: Video play failed:", e);
              setError("Video playback blocked. Interaction required.");
            });
          };
        }
      } catch (err) {
        console.error("AR_SYSTEM: Setup error:", err);
        setError("Optical link failure. Check camera/GPU status.");
        setLoading(false);
      }
    }

    setup();

    return () => {
      console.log("AR_SYSTEM: Cleaning up...");
      landmarker?.close();
      if (renderer) {
        renderer.dispose();
      }
      if (animationFrameId) cancelAnimationFrame(animationFrameId);
    };
  }, []);

  // Handle Model Upload
  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (event) => {
      const contents = event.target?.result;
      if (contents) {
        const loader = new GLTFLoader();
        loader.parse(contents as ArrayBuffer, '', (gltf) => {
          // Center and scale model
          const box = new THREE.Box3().setFromObject(gltf.scene);
          const size = box.getSize(new THREE.Vector3());
          const maxDim = Math.max(size.x, size.y, size.z);
          const scale = 1.0 / maxDim;
          gltf.scene.scale.set(scale, scale, scale);
          
          setCustomModel(gltf.scene);
          setActiveWatchId('custom');
        }, (error) => {
          console.error("GLTF Load Error:", error);
          alert("Invalid model file. Use .glb or .gltf");
        });
      }
    };
    reader.readAsArrayBuffer(file);
  };

  // Update watch model when selection changes - include custom model
  useEffect(() => {
    if (watchGroupRef.current) {
      while(watchGroupRef.current.children.length > 0){ 
        const child = watchGroupRef.current.children[0];
        if (child instanceof THREE.Mesh) {
          child.geometry.dispose();
          if (Array.isArray(child.material)) child.material.forEach(m => m.dispose());
          else child.material.dispose();
        }
        watchGroupRef.current.remove(child); 
      }

      if (activeWatchId === 'custom' && customModel) {
        watchGroupRef.current.add(customModel.clone());
      } else {
        createWatchModel(watchGroupRef.current, activeWatchId);
      }
    }
  }, [activeWatchId, customModel]);

  const createWatchModel = (group: THREE.Group, type: string) => {
    if (type === 'cube') {
      const geom = new THREE.BoxGeometry(1.2, 1.2, 1.2);
      const mat = new THREE.MeshStandardMaterial({ 
        color: 0x007AFF, 
        metalness: 0.5, 
        roughness: 0.2,
        transparent: true,
        opacity: 0.8
      });
      group.add(new THREE.Mesh(geom, mat));
      return;
    }

    if (type === 'tetra') {
      const geom = new THREE.TetrahedronGeometry(1.0);
      const mat = new THREE.MeshStandardMaterial({ 
        color: 0x34C759, 
        emissive: 0x113311,
        metalness: 0.8
      });
      group.add(new THREE.Mesh(geom, mat));
      return;
    }

    const isSport = type === 'sport';
    
    // Case
    const faceRadius = 0.8;
    const faceThickness = 0.22;
    const faceGeometry = new THREE.CylinderGeometry(faceRadius, faceRadius * 0.95, faceThickness, 64);
    const faceMaterial = new THREE.MeshStandardMaterial({ 
      color: isSport ? 0x111111 : 0xEEEEEE,
      metalness: 0.9,
      roughness: isSport ? 0.4 : 0.1
    });
    const face = new THREE.Mesh(faceGeometry, faceMaterial);
    face.rotation.x = Math.PI / 2;
    group.add(face);

    // Bezel
    const bezelGeom = new THREE.TorusGeometry(faceRadius * 0.98, 0.05, 16, 100);
    const bezelMat = new THREE.MeshStandardMaterial({ color: isSport ? 0x333333 : 0xCCCCCC, metalness: 1 });
    const bezel = new THREE.Mesh(bezelGeom, bezelMat);
    bezel.position.z = faceThickness / 2;
    group.add(bezel);

    // Dial
    const dialGeometry = new THREE.CircleGeometry(faceRadius * 0.88, 64);
    const dialMaterial = new THREE.MeshStandardMaterial({ 
      color: isSport ? 0x050505 : 0x111111,
      roughness: 0.2
    });
    const dial = new THREE.Mesh(dialGeometry, dialMaterial);
    dial.position.z = faceThickness / 2 + 0.01;
    group.add(dial);

    // Band
    const bandWidth = 0.7;
    const bandRadius = 1.05;
    const bandGeometry = new THREE.TorusGeometry(bandRadius, 0.12, 16, 100, Math.PI * 1.3);
    const bandMaterial = new THREE.MeshStandardMaterial({ 
      color: isSport ? 0x222222 : 0x111111,
      roughness: 0.7
    });
    const band = new THREE.Mesh(bandGeometry, bandMaterial);
    band.rotation.y = Math.PI / 2;
    band.rotation.z = Math.PI / 2 + 0.25; 
    group.add(band);
  };

  // Start Camera
  // (Removed standalone camera effect to prevent race conditions; camera is now handled in setup loop)

  const lastFrameTime = useRef(performance.now());
  const predictLoop = () => {
    if (!videoRef.current || !landmarkerRef.current) {
      requestAnimationFrame(predictLoop);
      return;
    }

    const now = performance.now();
    const dt = now - lastFrameTime.current;
    if (dt > 100) {
      setFps(Math.round(1000 / dt));
      lastFrameTime.current = now;
    }

    if (containerRef.current) {
      const arContainer = containerRef.current.querySelector('#ar-viewport');
      if (arContainer && videoRef.current) {
        const { width, height } = arContainer.getBoundingClientRect();
        
        // Sync 3D canvas
        if (threeCanvasRef.current && rendererRef.current && cameraRef.current) {
          if (threeCanvasRef.current.width !== width || threeCanvasRef.current.height !== height) {
            rendererRef.current.setSize(width, height, false);
            cameraRef.current.aspect = width / height;
            cameraRef.current.updateProjectionMatrix();
          }
        }

        // Sync Debug canvas
        if (debugCanvasRef.current) {
          if (debugCanvasRef.current.width !== width || debugCanvasRef.current.height !== height) {
            debugCanvasRef.current.width = width;
            debugCanvasRef.current.height = height;
          }
        }
      }
    }

    if (videoRef.current.readyState < 2) {
      requestAnimationFrame(predictLoop);
      return;
    }

    const detections = landmarkerRef.current.detectForVideo(videoRef.current, now);
    
    // 2D Debug Drawing
    const ctx = debugCanvasRef.current?.getContext('2d');
    if (ctx && debugCanvasRef.current) {
      ctx.clearRect(0, 0, debugCanvasRef.current.width, debugCanvasRef.current.height);
      
      if (detections.landmarks && detections.landmarks.length > 0) {
        const landmarks = detections.landmarks[0];
        
        // Draw debug diagnostic info
        ctx.fillStyle = '#10b981';
        ctx.font = '12px monospace';
        ctx.fillText(`TRACKING: ACTIVE | Z: ${landmarks[0].z.toFixed(2)}`, 20, 30);
        
        // Draw debug dots
        landmarks.forEach(point => {
          ctx.beginPath();
          ctx.arc(point.x * debugCanvasRef.current!.width, point.y * debugCanvasRef.current!.height, 4, 0, Math.PI * 2);
          ctx.fill();
        });

        updateWatchPosition(landmarks);
        if (watchGroupRef.current) watchGroupRef.current.visible = true;
      } else {
        if (watchGroupRef.current) watchGroupRef.current.visible = false;
        // Reset smoothing when tracking is lost
        isFirstFrame.current = true;
        ctx.fillStyle = '#ef4444';
        ctx.font = '12px monospace';
        ctx.fillText('TRACKING: NO TARGET DETECTED', 20, 30);
      }
    }

    if (rendererRef.current && sceneRef.current && cameraRef.current) {
      rendererRef.current.render(sceneRef.current, cameraRef.current);
    }

    requestAnimationFrame(predictLoop);
  };

  // Smoothing refs
  const smoothedPos = useRef(new THREE.Vector3());
  const smoothedQuat = useRef(new THREE.Quaternion());
  const smoothedScale = useRef(new THREE.Vector3(1, 1, 1));
  const isFirstFrame = useRef(true);

  const updateWatchPosition = (landmarks: Landmark[]) => {
    if (!watchGroupRef.current || !cameraRef.current) return;

    // 1. BASE LANDMARKS
    const wrist = landmarks[0];
    const indexBase = landmarks[5];
    const midBase = landmarks[9];
    const pinkyBase = landmarks[17];

    // 2. COORDINATE TRANSFORM
    // Maps [0,1] normalized coordinates to Three.js view space
    const targetX = (wrist.x - 0.5) * 8;
    const targetY = -(wrist.y - 0.5) * 6;
    const targetZ = (wrist.z * 5); 

    // Adjust anchor slightly away from central wrist point towards palm
    // This makes the watch sit naturally on the wrist joint
    const anchorOffset = new THREE.Vector3(
      midBase.x - wrist.x,
      -(midBase.y - wrist.y),
      -(midBase.z - wrist.z)
    ).multiplyScalar(0.2); // Shift 20% towards mid-palm

    // 3. ROTATION CALCULATION
    // Forward direction: Wrist to index base
    const dir = new THREE.Vector3(midBase.x - wrist.x, -(midBase.y - wrist.y), -(midBase.z - wrist.z)).normalize();
    
    // Side vector: Index base to pinky base
    const v1 = new THREE.Vector3(indexBase.x - wrist.x, -(indexBase.y - wrist.y), -(indexBase.z - wrist.z));
    const v2 = new THREE.Vector3(pinkyBase.x - wrist.x, -(pinkyBase.y - wrist.y), -(pinkyBase.z - wrist.z));
    
    // Normal: Perpendicular to palm
    const normal = new THREE.Vector3().crossVectors(v1, v2).normalize();

    // Push the model "up" along the normal to stay on the surface of the skin
    const skinThickness = 0.12; 
    const surfaceOffset = normal.clone().multiplyScalar(skinThickness);

    const finalX = targetX + anchorOffset.x + surfaceOffset.x;
    const finalY = targetY + anchorOffset.y + surfaceOffset.y;
    const finalZ = targetZ + anchorOffset.z + surfaceOffset.z;
    
    // Create orthonormal basis
    const side = new THREE.Vector3().crossVectors(dir, normal).normalize();
    const up = new THREE.Vector3().crossVectors(side, dir).normalize();
    
    const matrix = new THREE.Matrix4();
    matrix.makeBasis(side, dir, up);
    
    const targetQuat = new THREE.Quaternion().setFromRotationMatrix(matrix);

    // 4. SCALE CALCULATION
    // Use the distance between index and pinky bases as a rigid scale reference
    const rawScale = v1.distanceTo(v2) * 18; 
    const targetScaleVec = new THREE.Vector3(rawScale, rawScale, rawScale);

    // 5. TEMPORAL SMOOTHING (Low Pass Filter)
    const lerpFactor = 0.15; // Lower = smoother, higher = more responsive
    const slerpFactor = 0.12;

    if (isFirstFrame.current) {
      smoothedPos.current.set(finalX, finalY, finalZ);
      smoothedQuat.current.copy(targetQuat);
      smoothedScale.current.copy(targetScaleVec);
      isFirstFrame.current = false;
    } else {
      smoothedPos.current.lerp(new THREE.Vector3(finalX, finalY, finalZ), lerpFactor);
      smoothedQuat.current.slerp(targetQuat, slerpFactor);
      smoothedScale.current.lerp(targetScaleVec, lerpFactor);
    }

    // Apply to Three.js Object
    watchGroupRef.current.position.copy(smoothedPos.current);
    watchGroupRef.current.quaternion.copy(smoothedQuat.current);
    watchGroupRef.current.scale.copy(smoothedScale.current);
  };

  return (
    <div className="flex h-screen w-full bg-white font-sans text-neutral-900" ref={containerRef}>
      {/* Left Section: AR Viewport */}
      <div id="ar-viewport" className="flex-1 relative bg-[#0F0F0F] overflow-hidden">
        {/* Video & Canvas */}
        <div className="absolute inset-0 scale-x-[-1]">
          <video 
            ref={videoRef} 
            className="w-full h-full object-cover" 
            playsInline 
            muted 
            autoPlay
          />
          <canvas 
            ref={threeCanvasRef} 
            className="absolute inset-0 w-full h-full pointer-events-none" 
          />
          <canvas 
            ref={debugCanvasRef} 
            className="absolute inset-0 w-full h-full pointer-events-none opacity-50" 
          />
        </div>

        {/* Overlay UI */}
        <div className="absolute inset-0 z-10 p-10 flex flex-col justify-between pointer-events-none">
          {/* Header */}
          <div className="flex justify-between items-start">
            <div className="space-y-1">
              <p className="text-[10px] tracking-[0.3em] text-white/40 uppercase font-bold">System Status</p>
              <div className="flex items-center space-x-2">
                <div className="w-2 h-2 rounded-full bg-emerald-500 shadow-[0_0_8px_#10b981] animate-pulse"></div>
                <p className="text-xs text-emerald-500 font-mono tracking-tighter">MEDIAPIPE_CORE: ACTIVE</p>
              </div>
            </div>
            <div className="text-right space-y-1">
              <p className="text-[10px] tracking-[0.3em] text-white/40 uppercase font-bold">Latency</p>
              <p className="text-xs text-white font-mono">{fps}fps / 16ms</p>
            </div>
          </div>

          {/* Center Guide (Optional) */}
          <div className="flex-1 flex items-center justify-center">
            {loading && !error && (
              <div className="text-center space-y-4">
                <div className="w-12 h-12 border border-white/20 border-t-white rounded-full animate-spin mx-auto" />
                <p className="text-[10px] text-white/40 uppercase tracking-[0.2em] animate-pulse">
                  {statusText}
                </p>
              </div>
            )}
            {error && (
              <div className="p-4 border border-red-500/30 bg-red-500/10 backdrop-blur-md rounded-lg max-w-xs text-center pointer-events-auto">
                <p className="text-red-400 text-xs font-mono">{error}</p>
              </div>
            )}
          </div>

          {/* Bottom Info */}
          <div className="flex justify-between items-end">
            <div className="max-w-xs">
              <h2 className="text-3xl font-serif text-white italic leading-tight">{activeWatch.name}</h2>
              <p className="text-white/40 text-[10px] mt-2 leading-relaxed tracking-wider font-mono uppercase">
                Tracking: Left Wrist • Calibration: Optimal 
              </p>
            </div>
            <div className="flex gap-4 pointer-events-auto">
              <button className="px-6 py-3 border border-white/20 text-white text-[10px] tracking-[0.2em] uppercase hover:bg-white hover:text-black transition-all duration-300">
                Snapshot
              </button>
              <button className="px-6 py-3 bg-white text-black text-[10px] tracking-[0.2em] uppercase font-bold hover:bg-neutral-200 transition-all duration-300" onClick={() => window.location.reload()}>
                Reset AR
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Right Section: Editorial Sidebar */}
      <div className="w-80 h-full flex flex-col p-8 border-l border-neutral-100 overflow-y-auto no-scrollbar">
        <div className="mb-12">
          <p className="text-[10px] tracking-[0.4em] text-neutral-400 uppercase font-bold mb-4">Atelier Series</p>
          <h1 className="text-4xl font-serif leading-[0.95] tracking-tight">
            TIMELESS <br/>
            <span className="italic text-neutral-300">Precision</span>
          </h1>
        </div>

        <div className="flex-1 space-y-10">
          {/* Specs */}
          <section>
            <h3 className="text-[10px] uppercase tracking-[0.2em] text-neutral-400 mb-6 font-bold border-b border-neutral-100 pb-2 flex items-center gap-2">
              <Box className="w-3 h-3" /> Specifications
            </h3>
            <div className="grid grid-cols-2 gap-y-4 gap-x-2">
              {Object.entries(activeWatch.specs).map(([key, value]) => (
                <div key={key}>
                  <p className="text-[10px] text-neutral-400 uppercase tracking-tighter">{key}</p>
                  <p className="text-xs font-medium">{value}</p>
                </div>
              ))}
            </div>
          </section>

          {/* Collection Selection */}
          <section>
            <h3 className="text-[10px] uppercase tracking-[0.2em] text-neutral-400 mb-6 font-bold border-b border-neutral-100 pb-2 flex items-center gap-2">
              <Layers className="w-3 h-3" /> Collection
            </h3>
            <div className="space-y-4">
              {WATCHES.map((w) => (
                <button
                  key={w.id}
                  onClick={() => {
                    if (w.id === 'custom') {
                      fileInputRef.current?.click();
                    } else {
                      setActiveWatchId(w.id);
                    }
                  }}
                  className={cn(
                    "w-full flex items-center space-x-4 p-2 rounded-xl transition-all duration-300 text-left group",
                    activeWatchId === w.id ? "bg-neutral-50 shadow-xs scale-[1.02]" : "opacity-40 grayscale hover:opacity-100 hover:grayscale-0"
                  )}
                >
                  <div className="w-10 h-10 rounded-full flex-shrink-0 flex items-center justify-center border border-neutral-100 transition-transform group-hover:scale-110" style={{ background: w.color }}>
                    {w.id === 'custom' ? <Upload className="w-4 h-4 text-white" /> : <Watch className="w-4 h-4 text-white/40" />}
                  </div>
                  <div>
                    <p className="text-xs font-bold tracking-tight">{w.name}</p>
                    <p className="text-[10px] text-neutral-400 font-mono italic">{w.series}</p>
                  </div>
                </button>
              ))}
              
              <input 
                type="file" 
                ref={fileInputRef} 
                className="hidden" 
                accept=".glb,.gltf" 
                onChange={handleFileUpload} 
              />
            </div>
          </section>

          {/* Trust Badges */}
          <div className="flex gap-4 border-t border-neutral-100 pt-8">
            <div className="flex-1 flex flex-col items-center gap-1 opacity-20 text-center">
              <ShieldCheck className="w-5 h-5 text-neutral-900 mx-auto" />
              <p className="text-[8px] uppercase tracking-widest font-bold">Secure</p>
            </div>
            <div className="flex-1 flex flex-col items-center gap-1 opacity-20 text-center">
              <Zap className="w-5 h-5 text-neutral-900 mx-auto" />
              <p className="text-[8px] uppercase tracking-widest font-bold">Fast-TRK</p>
            </div>
          </div>
        </div>

        {/* Action Section */}
        <div className="mt-12">
          <p className="text-2xl font-serif mb-6 text-neutral-800 tracking-tight">{activeWatch.price}</p>
          <button className="w-full py-4 bg-neutral-900 text-white text-[10px] tracking-[0.3em] uppercase font-bold hover:bg-black transition-colors rounded-xs shadow-xl shadow-neutral-900/10">
            Add to Archive
          </button>
          <p className="text-center mt-4 text-[9px] text-neutral-300 font-mono uppercase tracking-widest">
            ID: AS-{activeWatchId.toUpperCase()}-2026
          </p>
        </div>
      </div>
    </div>
  );
}
