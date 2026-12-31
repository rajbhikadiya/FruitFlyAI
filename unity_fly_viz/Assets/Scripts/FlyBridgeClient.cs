using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

namespace FruitFlyViz
{
    /// <summary>
    /// Self-contained Unity Play controller:
    /// - Automatically launches Python's `live_bridge.py` (`127.0.0.1:8766`) and offline
    ///   `chatbot.py --web` (`127.0.0.1:8768`) if not already running externally.
    /// - Streams 68-body MuJoCo kinematics & 165k-neuron connectome telemetry at real time.
    /// - Exposes interactive physics controls + an embedded Offline Task Chatbot HUD.
    /// </summary>
    public class FlyBridgeClient : MonoBehaviour
    {
        public string host = "127.0.0.1";
        public int port = 8766;
        public int chatbotPort = 8768;
        public bool autoStartLocalEngine = true;
        public FlyMeshLoader meshLoader;
        public FlyOrbitCamera orbitCam;

        private readonly object _lock = new object();
        private Dictionary<string, object> _latestFrame;
        private bool _hasNewFrame;
        private bool _connected;
        private volatile bool _stop;
        private Thread _netThread;
        private StreamWriter _writer;

        // Managed child processes (only terminated on quit if spawned by Unity)
        private Process _bridgeProc;
        private Process _chatbotProc;
        private bool _ownsBridgeProc;
        private bool _ownsChatbotProc;
        private string _projectStatusNote = "";

        // UI / control state
        private bool _paused;
        private bool _proprio = true;
        private float _kGain = 1.0f;
        private float _speed = 1.0f;
        private string _activeMode = "force";
        private string _activeDriver = "DNg100";

        // Embedded Chatbot HUD state
        private bool _showChatbot = true;
        private string _chatInput = "";
        private string _chatReply = "Offline Task Chatbot ready. Try: 'show results', 'run verify coupling signs', 'switch to position mode', or 'help'.";
        private bool _chatBusy;
        private Vector2 _chatScroll;

        // Telemetry display cache
        private double _simTime;
        private double _heightCm = 0.132;
        private double _pitchRad;
        private double _rollRad;
        private double _fwdCmS;
        private double _spikesPerSec;
        private double _vncActiveFrac;
        private double _dna01Hz;
        private double _dna02Hz;
        private double _dng100Hz;
        private double _mdnHz;
        private double _dnp09Hz;
        private double _wingFreqHz;
        private int _flowersCollected;
        private bool _hasFlowerTarget;
        private string _modeLabel = "Initializing FlyMesh & local engine...";
        private readonly float[] _contacts = new float[6];
        private readonly float[] _tibiaRad = new float[6];
        private readonly Dictionary<string, float[]> _kneePools = new Dictionary<string, float[]>();

        private GUIStyle _panelStyle;
        private GUIStyle _headerStyle;
        private GUIStyle _labelStyle;
        private GUIStyle _monoStyle;
        private Texture2D _bgTex;
        private Texture2D _barBgTex;
        private Texture2D _cyanTex;
        private Texture2D _greenTex;
        private Texture2D _amberTex;

        private static readonly string[] LegNames = { "T1L", "T1R", "T2L", "T2R", "T3L", "T3R" };

        private void Awake()
        {
            Application.runInBackground = true;
            if (meshLoader == null) meshLoader = GetComponent<FlyMeshLoader>();
            if (meshLoader == null) meshLoader = gameObject.AddComponent<FlyMeshLoader>();
            meshLoader.BuildFromStreamingAssets();

            if (orbitCam == null && Camera.main != null)
            {
                orbitCam = Camera.main.GetComponent<FlyOrbitCamera>();
                if (orbitCam == null) orbitCam = Camera.main.gameObject.AddComponent<FlyOrbitCamera>();
            }
            if (orbitCam != null) orbitCam.target = meshLoader.ThoraxTransform;
        }

        private void Start()
        {
            _netThread = new Thread(NetworkLoop) { IsBackground = true };
            _netThread.Start();

            if (autoStartLocalEngine)
            {
                new Thread(EnsureLocalEngineRunning) { IsBackground = true }.Start();
            }
        }

        private void OnDestroy()
        {
            _stop = true;
            try { _writer?.Close(); } catch { }
            StopManagedProcesses();
        }

        private static string FindFruitFlyRoot()
        {
            var candidates = new List<string>();
            string cur = Application.dataPath;
            for (int i = 0; i < 6 && !string.IsNullOrEmpty(cur); i++)
            {
                candidates.Add(cur);
                DirectoryInfo parent = Directory.GetParent(cur);
                cur = parent?.FullName;
            }
            candidates.Add(@"C:\FruitFlyAI");

            foreach (string root in candidates)
            {
                string therealfly = Path.Combine(root, "therealfly");
                if (File.Exists(Path.Combine(therealfly, "live_bridge.py")))
                {
                    return root;
                }
            }
            return null;
        }

        private static string ResolvePythonExe(string rootDir)
        {
            if (!string.IsNullOrEmpty(rootDir))
            {
                string venvPy = Path.Combine(rootDir, ".venv312", "Scripts", "python.exe");
                if (File.Exists(venvPy)) return venvPy;
            }
            const string defaultVenv = @"C:\FruitFlyAI\.venv312\Scripts\python.exe";
            if (File.Exists(defaultVenv)) return defaultVenv;
            return "python";
        }

        private static bool IsTcpPortOpen(string h, int p, int timeoutMs = 250)
        {
            try
            {
                using (var c = new TcpClient())
                {
                    var ar = c.BeginConnect(h, p, null, null);
                    if (!ar.AsyncWaitHandle.WaitOne(timeoutMs)) return false;
                    c.EndConnect(ar);
                    return true;
                }
            }
            catch
            {
                return false;
            }
        }

        private Process SpawnPythonScript(string rootDir, string scriptName, string args)
        {
            string py = ResolvePythonExe(rootDir);
            string workDir = Path.Combine(rootDir, "therealfly");
            string brainDir = Path.Combine(rootDir, "flybrain");

            var psi = new ProcessStartInfo
            {
                FileName = py,
                Arguments = $"\"{Path.Combine(workDir, scriptName)}\" {args}",
                WorkingDirectory = workDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };

            string prevPyPath = Environment.GetEnvironmentVariable("PYTHONPATH") ?? "";
            if (Directory.Exists(brainDir))
            {
                psi.EnvironmentVariables["PYTHONPATH"] = string.IsNullOrEmpty(prevPyPath)
                    ? brainDir
                    : brainDir + Path.PathSeparator + prevPyPath;
            }

            var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
            proc.OutputDataReceived += (_, e) =>
            {
                if (!string.IsNullOrEmpty(e.Data))
                {
                    UnityEngine.Debug.Log($"[{scriptName}] {e.Data}");
                }
            };
            proc.ErrorDataReceived += (_, e) =>
            {
                if (!string.IsNullOrEmpty(e.Data))
                {
                    UnityEngine.Debug.LogWarning($"[{scriptName}] {e.Data}");
                }
            };
            proc.Start();
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();
            return proc;
        }

        private void EnsureLocalEngineRunning()
        {
            string root = FindFruitFlyRoot();
            if (string.IsNullOrEmpty(root))
            {
                lock (_lock)
                {
                    _projectStatusNote = "FruitFlyAI folder not found; start live_bridge.py manually.";
                }
                return;
            }

            // Start offline chatbot server (if not running externally)
            if (!IsTcpPortOpen(host, chatbotPort, 200))
            {
                try
                {
                    var cp = SpawnPythonScript(root, "chatbot.py", $"--web --host {host} --port {chatbotPort} --no-browser");
                    lock (_lock)
                    {
                        _chatbotProc = cp;
                        _ownsChatbotProc = true;
                    }
                }
                catch (Exception ex)
                {
                    UnityEngine.Debug.LogWarning("Could not auto-start chatbot.py: " + ex.Message);
                }
            }

            // Start live_bridge.py (if not running externally)
            StartOrRestartBridge(_activeMode, _activeDriver, _proprio, onlyIfOffline: true);
        }

        private void StartOrRestartBridge(string mode, string driver, bool proprio, bool onlyIfOffline)
        {
            string root = FindFruitFlyRoot();
            if (string.IsNullOrEmpty(root))
            {
                lock (_lock) { _projectStatusNote = "Could not locate C:\\FruitFlyAI\\therealfly."; }
                return;
            }

            bool portBusy = IsTcpPortOpen(host, port, 250);
            if (onlyIfOffline && portBusy)
            {
                lock (_lock)
                {
                    _projectStatusNote = "Attached to running live_bridge.py.";
                    _modeLabel = "Connected to existing Python bridge...";
                }
                return;
            }

            if (!onlyIfOffline && _ownsBridgeProc && _bridgeProc != null && !_bridgeProc.HasExited)
            {
                try { _bridgeProc.Kill(); _bridgeProc.WaitForExit(1500); } catch { }
                _bridgeProc = null;
                _ownsBridgeProc = false;
                Thread.Sleep(250);
            }

            if (IsTcpPortOpen(host, port, 200))
            {
                // External bridge owns the port; send commands instead of spawning a second instance
                if (mode != "replay")
                {
                    SendCmd($"{{\"cmd\":\"set_mode\",\"mode\":\"{mode}\"}}");
                    SendCmd($"{{\"cmd\":\"set_driver\",\"driver\":\"{driver}\"}}");
                }
                return;
            }

            string cliArgs;
            if (mode == "replay")
            {
                string replayPath = Path.Combine(root, "therealfly", "build", "openloop_DRIVE+PROPRIO_0.npz");
                if (!File.Exists(replayPath))
                {
                    string buildDir = Path.Combine(root, "therealfly", "build");
                    string[] files = Directory.Exists(buildDir)
                        ? Directory.GetFiles(buildDir, "openloop_*.npz")
                        : Array.Empty<string>();
                    replayPath = files.Length > 0 ? files[0] : "";
                }
                if (string.IsNullOrEmpty(replayPath))
                {
                    lock (_lock)
                    {
                        _projectStatusNote = "No openloop_*.npz found; launching Force mode instead.";
                    }
                    mode = "force";
                    _activeMode = "force";
                    cliArgs = $"--host {host} --port {port} --mode force --driver {driver}";
                }
                else
                {
                    cliArgs = $"--host {host} --port {port} --replay \"{replayPath}\"";
                }
            }
            else
            {
                cliArgs = $"--host {host} --port {port} --mode {mode} --driver {driver}";
                if (!proprio) cliArgs += " --no-proprio";
            }

            try
            {
                lock (_lock)
                {
                    _modeLabel = $"Starting FlyBrainBio (165k neurons) + MuJoCo [{mode}]...";
                    _projectStatusNote = $"Launched local live_bridge.py ({mode} / {driver}).";
                }
                var bp = SpawnPythonScript(root, "live_bridge.py", cliArgs);
                lock (_lock)
                {
                    _bridgeProc = bp;
                    _ownsBridgeProc = true;
                }
            }
            catch (Exception ex)
            {
                lock (_lock)
                {
                    _projectStatusNote = "Failed starting live_bridge.py: " + ex.Message;
                }
                UnityEngine.Debug.LogError("Failed launching live_bridge.py: " + ex);
            }
        }

        private void StopManagedProcesses()
        {
            if (_ownsBridgeProc && _bridgeProc != null)
            {
                try { if (!_bridgeProc.HasExited) _bridgeProc.Kill(); } catch { }
                _bridgeProc = null;
                _ownsBridgeProc = false;
            }
            if (_ownsChatbotProc && _chatbotProc != null)
            {
                try { if (!_chatbotProc.HasExited) _chatbotProc.Kill(); } catch { }
                _chatbotProc = null;
                _ownsChatbotProc = false;
            }
        }

        private void StopLocalBridge()
        {
            if (_ownsBridgeProc && _bridgeProc != null)
            {
                try { if (!_bridgeProc.HasExited) _bridgeProc.Kill(); } catch { }
                _bridgeProc = null;
                _ownsBridgeProc = false;
                lock (_lock)
                {
                    _connected = false;
                    _projectStatusNote = "Stopped Unity-managed live_bridge.py.";
                    _modeLabel = "Bridge stopped (click Start Local Engine).";
                }
            }
        }

        private void NetworkLoop()
        {
            while (!_stop)
            {
                TcpClient client = null;
                try
                {
                    client = new TcpClient();
                    client.NoDelay = true;
                    var ar = client.BeginConnect(host, port, null, null);
                    if (!ar.AsyncWaitHandle.WaitOne(800))
                    {
                        client.Close();
                        Thread.Sleep(450);
                        continue;
                    }
                    client.EndConnect(ar);
                    lock (_lock)
                    {
                        _connected = true;
                        _writer = new StreamWriter(client.GetStream(), Encoding.UTF8) { AutoFlush = true };
                    }
                    using (var reader = new StreamReader(client.GetStream(), Encoding.UTF8))
                    {
                        while (!_stop)
                        {
                            string line = reader.ReadLine();
                            if (line == null) break;
                            if (line.Length == 0) continue;
                            var parsed = SimpleJson.Parse(line) as Dictionary<string, object>;
                            if (parsed == null) continue;
                            if (parsed.TryGetValue("kind", out object kindObj) && kindObj?.ToString() == "frame")
                            {
                                lock (_lock)
                                {
                                    _latestFrame = parsed;
                                    _hasNewFrame = true;
                                }
                            }
                        }
                    }
                }
                catch
                {
                    // Reconnect cleanly
                }
                finally
                {
                    lock (_lock)
                    {
                        _connected = false;
                        _writer = null;
                    }
                    try { client?.Close(); } catch { }
                }
                Thread.Sleep(600);
            }
        }

        private void SendCmd(string jsonLine)
        {
            lock (_lock)
            {
                if (_writer == null) return;
                try
                {
                    _writer.WriteLine(jsonLine);
                }
                catch { }
            }
        }

        private void AskChatbotAsync(string prompt)
        {
            if (string.IsNullOrWhiteSpace(prompt) || _chatBusy) return;
            string trimmed = prompt.Trim();
            _chatBusy = true;
            _chatReply = $"> {trimmed}\nRunning task...";

            new Thread(() =>
            {
                string replyText = "";
                try
                {
                    string jsonPayload = "{\"message\":\"" + EscapeJson(trimmed) + "\"}";
                    byte[] bytes = Encoding.UTF8.GetBytes(jsonPayload);
                    var req = (HttpWebRequest)WebRequest.Create($"http://{host}:{chatbotPort}/api/chat");
                    req.Method = "POST";
                    req.ContentType = "application/json";
                    req.Timeout = 10000;
                    req.ContentLength = bytes.Length;
                    using (Stream rs = req.GetRequestStream()) rs.Write(bytes, 0, bytes.Length);
                    using (var resp = (HttpWebResponse)req.GetResponse())
                    using (var sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                    {
                        string raw = sr.ReadToEnd();
                        var parsed = SimpleJson.Parse(raw) as Dictionary<string, object>;
                        if (parsed != null)
                        {
                            replyText = parsed.ContainsKey("reply") ? parsed["reply"]?.ToString() : raw;
                            if (parsed.TryGetValue("state", out object stObj) && stObj is Dictionary<string, object> st
                                && st.TryGetValue("bridge", out object brObj) && brObj is Dictionary<string, object> br)
                            {
                                string m = br.ContainsKey("mode") ? br["mode"]?.ToString() : null;
                                string d = br.ContainsKey("driver") ? br["driver"]?.ToString() : null;
                                if (!string.IsNullOrEmpty(m)) _activeMode = m;
                                if (!string.IsNullOrEmpty(d)) _activeDriver = d;
                            }
                        }
                        else
                        {
                            replyText = raw;
                        }
                    }
                }
                catch (Exception ex)
                {
                    replyText = "Chatbot HTTP unavailable yet (waiting for chatbot.py --web on 127.0.0.1:" + chatbotPort + "): " + ex.Message;
                }
                finally
                {
                    lock (_lock)
                    {
                        _chatReply = $"> {trimmed}\n{replyText}";
                        _chatBusy = false;
                    }
                }
            }) { IsBackground = true }.Start();
        }

        private static string EscapeJson(string s)
        {
            return s.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", "\\n").Replace("\r", "");
        }

        private void Update()
        {
            Dictionary<string, object> frame = null;
            lock (_lock)
            {
                if (_hasNewFrame && _latestFrame != null)
                {
                    frame = _latestFrame;
                    _hasNewFrame = false;
                }
            }
            if (frame == null) return;

            _simTime = SimpleJson.AsDouble(frame.ContainsKey("t") ? frame["t"] : null);
            _heightCm = SimpleJson.AsDouble(frame.ContainsKey("height_cm") ? frame["height_cm"] : null, 0.132);
            _pitchRad = SimpleJson.AsDouble(frame.ContainsKey("pitch_rad") ? frame["pitch_rad"] : null);
            _rollRad = SimpleJson.AsDouble(frame.ContainsKey("roll_rad") ? frame["roll_rad"] : null);
            _fwdCmS = SimpleJson.AsDouble(frame.ContainsKey("forward_cm_s") ? frame["forward_cm_s"] : null);
            if (frame.TryGetValue("label", out object lbl) && lbl != null) _modeLabel = lbl.ToString();
            if (frame.TryGetValue("driver", out object drv) && drv != null && drv.ToString().Length > 0)
            {
                _activeDriver = drv.ToString();
            }

            var contactsList = frame.ContainsKey("contacts_dyn") ? frame["contacts_dyn"] as List<object> : null;
            if (contactsList != null)
            {
                for (int i = 0; i < Mathf.Min(6, contactsList.Count); i++)
                    _contacts[i] = (float)SimpleJson.AsDouble(contactsList[i]);
            }

            if (frame.TryGetValue("tibia_rad", out object tibObj) && tibObj is List<object> tibList)
            {
                for (int i = 0; i < Mathf.Min(6, tibList.Count); i++)
                    _tibiaRad[i] = (float)SimpleJson.AsDouble(tibList[i]);
            }

            if (frame.TryGetValue("brain", out object brainObj) && brainObj is Dictionary<string, object> br)
            {
                _spikesPerSec = SimpleJson.AsDouble(br.ContainsKey("spikes_per_sec") ? br["spikes_per_sec"] : null);
                _vncActiveFrac = SimpleJson.AsDouble(br.ContainsKey("vnc_active_frac") ? br["vnc_active_frac"] : null);
                _dna01Hz = SimpleJson.AsDouble(br.ContainsKey("DNa01_hz") ? br["DNa01_hz"] : null);
                _dna02Hz = SimpleJson.AsDouble(br.ContainsKey("DNa02_hz") ? br["DNa02_hz"] : null);
                _dng100Hz = SimpleJson.AsDouble(br.ContainsKey("DNg100_hz") ? br["DNg100_hz"] : null);
                _mdnHz = SimpleJson.AsDouble(br.ContainsKey("MDN_hz") ? br["MDN_hz"] : null);
                _dnp09Hz = SimpleJson.AsDouble(br.ContainsKey("DNp09_hz") ? br["DNp09_hz"] : null);
                _wingFreqHz = SimpleJson.AsDouble(br.ContainsKey("wing_freq_hz") ? br["wing_freq_hz"] : null);

                if (br.TryGetValue("knee_pools_hz", out object kpObj) && kpObj is Dictionary<string, object> kp)
                {
                    foreach (var kv in kp)
                    {
                        if (kv.Value is List<object> pair && pair.Count >= 2)
                        {
                            _kneePools[kv.Key] = new[]
                            {
                                (float)SimpleJson.AsDouble(pair[0]),
                                (float)SimpleJson.AsDouble(pair[1])
                            };
                        }
                    }
                }
            }

            _flowersCollected = frame.ContainsKey("flowers_collected") ? SimpleJson.AsInt(frame["flowers_collected"], 0) : 0;
            var flowerList = frame.ContainsKey("flower_cm") ? frame["flower_cm"] as List<object> : null;
            _hasFlowerTarget = flowerList != null && flowerList.Count >= 3;

            var bodiesList = frame.ContainsKey("bodies") ? frame["bodies"] as List<object> : null;
            meshLoader.ApplyBodyPoses(bodiesList, contactsList);
            meshLoader.UpdateFlowerTarget(flowerList, _flowersCollected);
        }

        private void EnsureStyles()
        {
            if (_panelStyle != null) return;
            _bgTex = MakeTex(new Color(0.04f, 0.07f, 0.13f, 0.88f));
            _barBgTex = MakeTex(new Color(0.11f, 0.19f, 0.29f, 1f));
            _cyanTex = MakeTex(new Color(0.39f, 0.85f, 0.95f, 1f));
            _greenTex = MakeTex(new Color(0.49f, 0.88f, 0.68f, 1f));
            _amberTex = MakeTex(new Color(0.96f, 0.77f, 0.42f, 1f));

            _panelStyle = new GUIStyle(GUI.skin.box) { normal = { background = _bgTex }, padding = new RectOffset(10, 10, 10, 10) };
            _headerStyle = new GUIStyle(GUI.skin.label) { fontSize = 14, fontStyle = FontStyle.Bold, normal = { textColor = new Color(0.93f, 0.96f, 1f) } };
            _labelStyle = new GUIStyle(GUI.skin.label) { fontSize = 12, normal = { textColor = new Color(0.84f, 0.90f, 0.97f) } };
            _monoStyle = new GUIStyle(GUI.skin.label) { fontSize = 11, wordWrap = true, normal = { textColor = new Color(0.66f, 0.78f, 0.90f) } };
        }

        private static Texture2D MakeTex(Color c)
        {
            var t = new Texture2D(1, 1);
            t.SetPixel(0, 0, c);
            t.Apply();
            return t;
        }

        private void OnGUI()
        {
            EnsureStyles();

            // Top status bar
            GUI.Box(new Rect(12, 10, Screen.width - 24, 38), GUIContent.none, _panelStyle);
            GUI.Label(
                new Rect(24, 17, 430, 24),
                _connected ? $"LIVE BRIDGE CONNECTED  (tcp://{host}:{port})" : $"CONNECTING TO ENGINE  (tcp://{host}:{port})",
                _headerStyle
            );
            GUI.contentColor = _connected ? new Color(0.49f, 0.88f, 0.68f) : new Color(0.96f, 0.77f, 0.42f);
            GUI.Label(new Rect(460, 19, Screen.width - 610, 22), _modeLabel, _labelStyle);
            GUI.contentColor = Color.white;
            if (GUI.Button(new Rect(Screen.width - 140, 16, 120, 26), _showChatbot ? "Hide Chatbot" : "Show Chatbot"))
            {
                _showChatbot = !_showChatbot;
            }

            // Left control panel
            GUILayout.BeginArea(new Rect(12, 58, 290, Screen.height - 70), _panelStyle);
            GUILayout.Label("SIMULATION CONTROLS", _headerStyle);
            GUILayout.Space(4);

            bool managedAlive = _ownsBridgeProc && _bridgeProc != null && !_bridgeProc.HasExited;
            GUILayout.BeginHorizontal();
            if (!managedAlive && !_connected)
            {
                if (GUILayout.Button("Start Local Engine"))
                {
                    new Thread(() => StartOrRestartBridge(_activeMode, _activeDriver, _proprio, onlyIfOffline: false)) { IsBackground = true }.Start();
                }
            }
            else if (managedAlive)
            {
                if (GUILayout.Button("Stop Local Engine")) StopLocalBridge();
            }
            GUILayout.EndHorizontal();

            GUILayout.BeginHorizontal();
            if (GUILayout.Button(_paused ? "Resume" : "Pause"))
            {
                _paused = !_paused;
                SendCmd(_paused ? "{\"cmd\":\"pause\"}" : "{\"cmd\":\"resume\"}");
            }
            if (GUILayout.Button("Reset Fly"))
            {
                SendCmd("{\"cmd\":\"reset\"}");
            }
            GUILayout.EndHorizontal();

            GUILayout.Space(6);
            GUILayout.Label("Physics Mode:", _labelStyle);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button(_activeMode == "force" ? "[Force (Pure)]" : "Force (Pure)"))
            {
                string prev = _activeMode;
                _activeMode = "force";
                if (prev == "replay")
                    new Thread(() => StartOrRestartBridge("force", _activeDriver, _proprio, onlyIfOffline: false)) { IsBackground = true }.Start();
                else
                    SendCmd("{\"cmd\":\"set_mode\",\"mode\":\"force\"}");
            }
            if (GUILayout.Button(_activeMode == "position" ? "[Posture Assist]" : "Posture Assist"))
            {
                string prev = _activeMode;
                _activeMode = "position";
                if (prev == "replay")
                    new Thread(() => StartOrRestartBridge("position", _activeDriver, _proprio, onlyIfOffline: false)) { IsBackground = true }.Start();
                else
                    SendCmd("{\"cmd\":\"set_mode\",\"mode\":\"position\"}");
            }
            GUILayout.EndHorizontal();

            GUILayout.BeginHorizontal();
            if (GUILayout.Button(_activeMode == "flight" ? "[Fly! (Wings)]" : "Fly! (Wings)"))
            {
                string prev = _activeMode;
                _activeMode = "flight";
                if (prev == "replay")
                    new Thread(() => StartOrRestartBridge("flight", _activeDriver, _proprio, onlyIfOffline: false)) { IsBackground = true }.Start();
                else
                    SendCmd("{\"cmd\":\"set_mode\",\"mode\":\"flight\"}");
            }
            if (GUILayout.Button(_activeMode == "replay" ? "[Replay (.npz)]" : "Replay (.npz)"))
            {
                _activeMode = "replay";
                new Thread(() => StartOrRestartBridge("replay", _activeDriver, _proprio, onlyIfOffline: false)) { IsBackground = true }.Start();
            }
            GUILayout.EndHorizontal();

            GUILayout.BeginHorizontal();
            if (GUILayout.Button(_activeMode == "auto_walk" ? "[Auto Bee Walk]" : "Auto Bee Walk"))
            {
                string prev = _activeMode;
                _activeMode = "auto_walk";
                if (prev == "replay")
                    new Thread(() => StartOrRestartBridge("auto_walk", _activeDriver, _proprio, onlyIfOffline: false)) { IsBackground = true }.Start();
                else
                    SendCmd("{\"cmd\":\"set_mode\",\"mode\":\"auto_walk\"}");
            }
            if (GUILayout.Button(_activeMode == "auto_fly" ? "[Auto Bee Fly]" : "Auto Bee Fly"))
            {
                string prev = _activeMode;
                _activeMode = "auto_fly";
                if (prev == "replay")
                    new Thread(() => StartOrRestartBridge("auto_fly", _activeDriver, _proprio, onlyIfOffline: false)) { IsBackground = true }.Start();
                else
                    SendCmd("{\"cmd\":\"set_mode\",\"mode\":\"auto_fly\"}");
            }
            GUILayout.EndHorizontal();

            GUILayout.Space(6);
            GUILayout.Label("Descending Driver:", _labelStyle);
            foreach (string drv in new[] { "DNg100", "DNa01+DNa02", "DNg100+DNb08", "NODRIVE" })
            {
                if (GUILayout.Button(_activeDriver == drv ? $"> {drv} <" : drv))
                {
                    _activeDriver = drv;
                    SendCmd($"{{\"cmd\":\"set_driver\",\"driver\":\"{drv}\"}}");
                }
            }

            GUILayout.Space(4);
            bool nextProp = GUILayout.Toggle(_proprio, " Proprioception Feedback (Stage 3)");
            if (nextProp != _proprio)
            {
                _proprio = nextProp;
                SendCmd($"{{\"cmd\":\"set_proprio\",\"enabled\":{(_proprio ? "true" : "false")}}}");
            }

            GUILayout.Space(4);
            GUILayout.Label($"Motor Coupling Gain K = {_kGain:F2}x", _monoStyle);
            float nextK = GUILayout.HorizontalSlider(_kGain, 0.2f, 2.5f);
            if (Mathf.Abs(nextK - _kGain) > 0.02f)
            {
                _kGain = nextK;
                SendCmd($"{{\"cmd\":\"set_k\",\"k\":{_kGain:F2}}}");
            }

            GUILayout.Space(6);
            GUILayout.Label("Playback Speed:", _monoStyle);
            GUILayout.BeginHorizontal();
            foreach (float sp in new[] { 0.25f, 0.5f, 1.0f, 2.0f })
            {
                if (GUILayout.Button($"{sp:G}x"))
                {
                    _speed = sp;
                    SendCmd($"{{\"cmd\":\"set_speed\",\"speed\":{_speed:F2}}}");
                }
            }
            GUILayout.EndHorizontal();

            GUILayout.Space(8);
            GUILayout.Label("CAMERA PRESETS (Drag=Orbit, Scroll=Zoom)", _monoStyle);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("3/4")) orbitCam?.SetPreset("iso");
            if (GUILayout.Button("Side")) orbitCam?.SetPreset("side");
            if (GUILayout.Button("Top")) orbitCam?.SetPreset("top");
            if (GUILayout.Button("Front")) orbitCam?.SetPreset("front");
            GUILayout.EndHorizontal();

            if (!string.IsNullOrEmpty(_projectStatusNote))
            {
                GUILayout.Space(6);
                GUILayout.Label(_projectStatusNote, _monoStyle);
            }
            GUILayout.EndArea();

            // Right telemetry panel
            GUILayout.BeginArea(new Rect(Screen.width - 322, 58, 310, Screen.height - 70), _panelStyle);
            GUILayout.Label("BODY & CONNECTOME TELEMETRY", _headerStyle);
            GUILayout.Label($"t = {_simTime:F2} s   |   height = {_heightCm:F4} cm", _monoStyle);
            GUILayout.Label($"pitch = {_pitchRad:+0.000;-0.000} rad  |  roll = {_rollRad:+0.000;-0.000}", _monoStyle);
            GUILayout.Label($"forward vel = {_fwdCmS:+0.00;-0.00} cm/s  |  wing = {_wingFreqHz:F0} Hz", _monoStyle);
            if (_hasFlowerTarget || _flowersCollected > 0)
            {
                GUI.contentColor = new Color(1.0f, 0.84f, 0.25f);
                GUILayout.Label($"Bee Nectar Foraging: Flowers Collected = {_flowersCollected}", _labelStyle);
                GUI.contentColor = Color.white;
            }

            GUILayout.Space(6);
            GUILayout.Label($"CNS Firing: {_spikesPerSec:N0} spk/s  (VNC {_vncActiveFrac * 100.0:F1}%)", _labelStyle);
            DrawMeter("DNg100 (walking)", (float)_dng100Hz, 250f, _greenTex);
            DrawMeter("DNa01 (forward/steer)", (float)_dna01Hz, 250f, _cyanTex);
            DrawMeter("DNa02 (steering)", (float)_dna02Hz, 250f, _cyanTex);
            DrawMeter("MDN (backward)", (float)_mdnHz, 250f, _amberTex);
            DrawMeter("DNp09 (stop)", (float)_dnp09Hz, 250f, _amberTex);

            GUILayout.Space(6);
            GUILayout.Label("CLAW TOUCH FORCES (dyn) & TIBIA (rad)", _labelStyle);
            for (int i = 0; i < 6; i++)
            {
                string leg = LegNames[i];
                DrawMeter($"{leg} {_contacts[i]:F2}d ({_tibiaRad[i]:+0.00;-0.00}r)", _contacts[i], 0.45f, _greenTex);
            }

            if (_kneePools.Count > 0)
            {
                GUILayout.Space(4);
                GUILayout.Label("KNEE FLEXOR / EXTENSOR POOLS (Hz)", _labelStyle);
                foreach (string leg in LegNames)
                {
                    if (_kneePools.TryGetValue(leg, out float[] pair))
                        DrawMeter($"{leg} Flx {pair[0]:F0} / Ext {pair[1]:F0}", pair[0] + pair[1], 200f, _cyanTex);
                }
            }
            GUILayout.EndArea();

            // Bottom center offline task chatbot bar
            if (_showChatbot && Screen.width > 920)
            {
                float cw = Screen.width - 644f;
                GUILayout.BeginArea(new Rect(312, Screen.height - 172, cw, 160), _panelStyle);
                GUILayout.BeginHorizontal();
                GUILayout.Label("OFFLINE TASK CHATBOT", _headerStyle);
                GUILayout.FlexibleSpace();
                if (GUILayout.Button("Help", GUILayout.Width(50))) AskChatbotAsync("help");
                if (GUILayout.Button("Bee Walk", GUILayout.Width(68))) AskChatbotAsync("start autonomous walk");
                if (GUILayout.Button("Bee Fly", GUILayout.Width(60))) AskChatbotAsync("start autonomous flight");
                if (GUILayout.Button("Fly!", GUILayout.Width(48))) AskChatbotAsync("start flying");
                if (GUILayout.Button("Results", GUILayout.Width(60))) AskChatbotAsync("show results");
                if (GUILayout.Button("Jobs", GUILayout.Width(50))) AskChatbotAsync("job status");
                GUILayout.EndHorizontal();

                string currentReply;
                lock (_lock) currentReply = _chatReply;
                _chatScroll = GUILayout.BeginScrollView(_chatScroll, GUILayout.Height(74));
                GUILayout.Label(currentReply, _monoStyle);
                GUILayout.EndScrollView();

                GUILayout.BeginHorizontal();
                GUI.SetNextControlName("FlyChatInput");
                _chatInput = GUILayout.TextField(_chatInput);
                bool enterPressed = Event.current.type == EventType.KeyDown
                                    && (Event.current.keyCode == KeyCode.Return || Event.current.keyCode == KeyCode.KeypadEnter)
                                    && GUI.GetNameOfFocusedControl() == "FlyChatInput";
                if (GUILayout.Button(_chatBusy ? "Running..." : "Run Task", GUILayout.Width(90)) || enterPressed)
                {
                    string q = _chatInput;
                    _chatInput = "";
                    AskChatbotAsync(q);
                }
                GUILayout.EndHorizontal();
                GUILayout.EndArea();
            }
        }

        private void DrawMeter(string label, float value, float maxValue, Texture2D fillTex)
        {
            GUILayout.Label(label, _monoStyle);
            Rect r = GUILayoutUtility.GetRect(10, 10, GUILayout.ExpandWidth(true));
            GUI.DrawTexture(r, _barBgTex);
            float frac = maxValue > 0 ? Mathf.Clamp01(value / maxValue) : 0f;
            if (frac > 0.001f)
            {
                GUI.DrawTexture(new Rect(r.x, r.y, r.width * frac, r.height), fillTex);
            }
        }
    }
}
