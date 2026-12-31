using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.Rendering;

namespace FruitFlyViz
{
    /// <summary>
    /// Loads the compiled MuJoCo FlyBody anatomical meshes (`fly_meshes.bin`) and
    /// scene hierarchy (`fly_scene.json`) into 68 synchronized Unity Transforms.
    /// MuJoCo coordinates (cm, right-handed Z-up) map cleanly to Unity (left-handed Y-up)
    /// via (x, y, z) -> (x, z, y) * WorldScale and q_u = (-qx, -qz, -qy, qw).
    /// </summary>
    public class FlyMeshLoader : MonoBehaviour
    {
        public const float WorldScale = 10.0f; // 1 cm -> 10 Unity units (~3.5 units body length)

        private readonly Dictionary<int, Mesh> _meshes = new Dictionary<int, Mesh>();
        private readonly Dictionary<string, Material> _materials = new Dictionary<string, Material>();
        private readonly List<Transform> _bodyTransforms = new List<Transform>();
        private readonly List<Renderer> _contactIndicators = new List<Renderer>();
        private readonly List<Material> _contactMats = new List<Material>();
        private Shader _shader;
        private Transform _floorTransform;
        private float _floorY = -1.32f;
        private GameObject _flowerRoot;
        private Transform _flowerHalo;

        public IReadOnlyList<Transform> BodyTransforms => _bodyTransforms;
        public Transform ThoraxTransform { get; private set; }
        public bool IsLoaded { get; private set; }

        private static readonly string[] ClawBodies =
        {
            "claw_T1_left", "claw_T1_right",
            "claw_T2_left", "claw_T2_right",
            "claw_T3_left", "claw_T3_right"
        };

        public static Vector3 MjPosToUnity(double x, double y, double z)
        {
            return new Vector3((float)x * WorldScale, (float)z * WorldScale, (float)y * WorldScale);
        }

        public static Quaternion MjQuatToUnity(double qw, double qx, double qy, double qz)
        {
            return new Quaternion((float)-qx, (float)-qz, (float)-qy, (float)qw);
        }

        public void BuildFromStreamingAssets()
        {
            if (IsLoaded) return;

            bool usingSrp = GraphicsSettings.currentRenderPipeline != null;
            _shader = (usingSrp ? Shader.Find("Universal Render Pipeline/Lit") : null)
                      ?? Shader.Find("Standard")
                      ?? Shader.Find("Sprites/Default");

            string streaming = Application.streamingAssetsPath;
            string binPath = Path.Combine(streaming, "fly_meshes.bin");
            string jsonPath = Path.Combine(streaming, "fly_scene.json");

            if (!File.Exists(jsonPath) || !File.Exists(binPath))
            {
                Debug.LogWarning("FlyMeshLoader: StreamingAssets fly_scene.json / fly_meshes.bin not found; building fallback capsule fly.");
                BuildFallbackArena();
                return;
            }

            LoadMeshes(binPath);
            var manifest = SimpleJson.Parse(File.ReadAllText(jsonPath)) as Dictionary<string, object>;
            if (manifest == null) return;

            double floorZ = SimpleJson.AsDouble(manifest["floor_z"], -0.132);
            BuildArenaFloor((float)floorZ * WorldScale);

            var bodies = manifest["bodies"] as List<object>;
            if (bodies != null)
            {
                foreach (var item in bodies)
                {
                    var b = item as Dictionary<string, object>;
                    string bname = b?["name"]?.ToString() ?? $"body_{_bodyTransforms.Count}";
                    var go = new GameObject(bname);
                    go.transform.SetParent(transform, false);
                    _bodyTransforms.Add(go.transform);
                    if (bname == "thorax") ThoraxTransform = go.transform;
                }
            }

            var geoms = manifest["geoms"] as List<object>;
            if (geoms != null)
            {
                foreach (var item in geoms)
                {
                    var g = item as Dictionary<string, object>;
                    if (g == null) continue;
                    string gname = g["name"]?.ToString() ?? "geom";
                    if (gname == "floor") continue;

                    int bodyId = SimpleJson.AsInt(g["body_id"], 0);
                    if (bodyId < 0 || bodyId >= _bodyTransforms.Count) continue;

                    int meshId = SimpleJson.AsInt(g["mesh_id"], -1);
                    if (meshId < 0 || !_meshes.TryGetValue(meshId, out Mesh mesh)) continue;

                    var posArr = g["pos"] as List<object>;
                    var quatArr = g["quat"] as List<object>;
                    var rgbaArr = g["rgba"] as List<object>;

                    var child = new GameObject(gname);
                    child.transform.SetParent(_bodyTransforms[bodyId], false);
                    if (posArr != null && posArr.Count == 3)
                    {
                        child.transform.localPosition = MjPosToUnity(
                            SimpleJson.AsDouble(posArr[0]),
                            SimpleJson.AsDouble(posArr[1]),
                            SimpleJson.AsDouble(posArr[2])
                        );
                    }
                    if (quatArr != null && quatArr.Count == 4)
                    {
                        child.transform.localRotation = MjQuatToUnity(
                            SimpleJson.AsDouble(quatArr[0], 1.0),
                            SimpleJson.AsDouble(quatArr[1]),
                            SimpleJson.AsDouble(quatArr[2]),
                            SimpleJson.AsDouble(quatArr[3])
                        );
                    }

                    var mf = child.AddComponent<MeshFilter>();
                    mf.sharedMesh = mesh;
                    var mr = child.AddComponent<MeshRenderer>();
                    mr.sharedMaterial = GetColorMaterial(rgbaArr);
                }
            }

            // Attach glowing contact-force pads at the 6 tarsal claws
            foreach (string clawName in ClawBodies)
            {
                Transform clawTr = null;
                foreach (var tr in _bodyTransforms)
                {
                    if (tr.name == clawName) { clawTr = tr; break; }
                }
                if (clawTr == null) continue;
                var disc = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                disc.name = clawName + "_contact";
                Destroy(disc.GetComponent<Collider>());
                disc.transform.SetParent(clawTr, false);
                disc.transform.localPosition = Vector3.zero;
                disc.transform.localScale = Vector3.one * 0.04f;
                var mr = disc.GetComponent<Renderer>();
                var mat = CreateSolidMaterial(new Color(0.25f, 0.9f, 0.65f, 0.85f), transparent: true);
                mr.sharedMaterial = mat;
                _contactIndicators.Add(mr);
                _contactMats.Add(mat);
            }

            // Default neutral standing height until first telemetry frame arrives
            if (ThoraxTransform != null)
            {
                ThoraxTransform.localPosition = new Vector3(0f, 0.132f * WorldScale, 0f);
            }
            BuildFlowerTarget();
            IsLoaded = true;
        }

        private void BuildFlowerTarget()
        {
            if (_flowerRoot != null) return;
            _flowerRoot = new GameObject("NectarFlowerTarget");
            _flowerRoot.transform.SetParent(transform, false);

            // Golden nectar core sphere
            var core = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            core.name = "NectarCore";
            Destroy(core.GetComponent<Collider>());
            core.transform.SetParent(_flowerRoot.transform, false);
            core.transform.localScale = Vector3.one * 1.15f;
            core.GetComponent<Renderer>().sharedMaterial = CreateSolidMaterial(new Color(1.0f, 0.78f, 0.14f, 1.0f), transparent: false);

            // Translucent pink/magenta petal halo ring around core
            var halo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            halo.name = "FlowerPetalHalo";
            Destroy(halo.GetComponent<Collider>());
            halo.transform.SetParent(_flowerRoot.transform, false);
            halo.transform.localScale = new Vector3(2.4f, 0.55f, 2.4f);
            halo.GetComponent<Renderer>().sharedMaterial = CreateSolidMaterial(new Color(0.96f, 0.36f, 0.68f, 0.45f), transparent: true);
            _flowerHalo = halo.transform;

            _flowerRoot.SetActive(false);
        }

        public void UpdateFlowerTarget(List<object> flowerPosList, int flowersCollected)
        {
            if (_flowerRoot == null) BuildFlowerTarget();
            if (flowerPosList == null || flowerPosList.Count < 3)
            {
                if (_flowerRoot.activeSelf) _flowerRoot.SetActive(false);
                return;
            }
            if (!_flowerRoot.activeSelf) _flowerRoot.SetActive(true);
            Vector3 p = MjPosToUnity(
                SimpleJson.AsDouble(flowerPosList[0]),
                SimpleJson.AsDouble(flowerPosList[1]),
                SimpleJson.AsDouble(flowerPosList[2])
            );
            _flowerRoot.transform.localPosition = p;
            if (_flowerHalo != null)
            {
                float pulse = 1.0f + 0.15f * Mathf.Sin(Time.time * 4.5f);
                _flowerHalo.localScale = new Vector3(2.4f * pulse, 0.55f, 2.4f * pulse);
                _flowerHalo.localRotation = Quaternion.Euler(0f, Time.time * 55f, 0f);
            }
        }

        private void LoadMeshes(string binPath)
        {
            using (var br = new BinaryReader(File.Open(binPath, FileMode.Open, FileAccess.Read, FileShare.Read)))
            {
                uint magic = br.ReadUInt32();
                if (magic != 0x464C594Du)
                    throw new InvalidDataException($"Unexpected fly_meshes.bin magic: 0x{magic:X8}");
                uint nMeshes = br.ReadUInt32();
                for (uint m = 0; m < nMeshes; m++)
                {
                    int meshId = br.ReadInt32();
                    uint nVerts = br.ReadUInt32();
                    uint nFaces = br.ReadUInt32();

                    var verts = new Vector3[nVerts];
                    for (uint v = 0; v < nVerts; v++)
                    {
                        float mx = br.ReadSingle();
                        float my = br.ReadSingle();
                        float mz = br.ReadSingle();
                        verts[v] = new Vector3(mx * WorldScale, mz * WorldScale, my * WorldScale);
                    }

                    var norms = new Vector3[nVerts];
                    bool hasNormals = false;
                    for (uint v = 0; v < nVerts; v++)
                    {
                        float nx = br.ReadSingle();
                        float ny = br.ReadSingle();
                        float nz = br.ReadSingle();
                        var vec = new Vector3(nx, nz, ny);
                        if (vec.sqrMagnitude > 1e-6f) hasNormals = true;
                        norms[v] = vec;
                    }

                    var tris = new int[nFaces * 3];
                    for (uint f = 0; f < nFaces; f++)
                    {
                        int i0 = br.ReadInt32();
                        int i1 = br.ReadInt32();
                        int i2 = br.ReadInt32();
                        // Reverse winding due to Y<->Z reflection
                        tris[f * 3 + 0] = i0;
                        tris[f * 3 + 1] = i2;
                        tris[f * 3 + 2] = i1;
                    }

                    var mesh = new Mesh
                    {
                        name = $"fly_mesh_{meshId}",
                        indexFormat = nVerts > 65000 ? IndexFormat.UInt32 : IndexFormat.UInt16
                    };
                    mesh.SetVertices(verts);
                    if (hasNormals) mesh.SetNormals(norms);
                    mesh.SetTriangles(tris, 0);
                    if (!hasNormals) mesh.RecalculateNormals();
                    mesh.RecalculateBounds();
                    _meshes[meshId] = mesh;
                }
            }
        }

        private void BuildArenaFloor(float floorY)
        {
            _floorY = floorY;
            var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
            floor.name = "MuJoCoFloor";
            floor.transform.SetParent(transform, false);
            floor.transform.localPosition = new Vector3(0f, floorY, 0f);
            floor.transform.localScale = new Vector3(40f, 1f, 40f);
            _floorTransform = floor.transform;

            var tex = new Texture2D(64, 64, TextureFormat.RGBA32, false)
            {
                filterMode = FilterMode.Point,
                wrapMode = TextureWrapMode.Repeat
            };
            Color c1 = new Color(0.08f, 0.13f, 0.21f, 1f);
            Color c2 = new Color(0.12f, 0.19f, 0.29f, 1f);
            for (int y = 0; y < 64; y++)
            {
                for (int x = 0; x < 64; x++)
                {
                    bool odd = ((x / 32) + (y / 32)) % 2 == 1;
                    tex.SetPixel(x, y, odd ? c1 : c2);
                }
            }
            tex.Apply();

            var mat = new Material(_shader);
            if (mat.HasProperty("_BaseMap")) mat.SetTexture("_BaseMap", tex);
            if (mat.HasProperty("_MainTex")) mat.SetTexture("_MainTex", tex);
            mat.mainTextureScale = new Vector2(200f, 200f);
            if (mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness", 0.18f);
            floor.GetComponent<Renderer>().sharedMaterial = mat;
        }

        private void BuildFallbackArena()
        {
            BuildArenaFloor(-1.32f);
            var body = GameObject.CreatePrimitive(PrimitiveType.Capsule);
            body.name = "thorax";
            body.transform.SetParent(transform, false);
            body.transform.localScale = new Vector3(0.4f, 0.5f, 0.4f);
            body.transform.localRotation = Quaternion.Euler(90f, 0f, 0f);
            ThoraxTransform = body.transform;
            _bodyTransforms.Add(body.transform);
            BuildFlowerTarget();
            IsLoaded = true;
        }

        private Material GetColorMaterial(List<object> rgba)
        {
            Color col = new Color(0.674f, 0.35f, 0.143f, 1f);
            if (rgba != null && rgba.Count >= 4)
            {
                col = new Color(
                    (float)SimpleJson.AsDouble(rgba[0], 0.67),
                    (float)SimpleJson.AsDouble(rgba[1], 0.35),
                    (float)SimpleJson.AsDouble(rgba[2], 0.14),
                    (float)SimpleJson.AsDouble(rgba[3], 1.0)
                );
            }
            string key = $"{col.r:F3}_{col.g:F3}_{col.b:F3}_{col.a:F3}";
            if (_materials.TryGetValue(key, out Material cached)) return cached;
            var mat = CreateSolidMaterial(col, col.a < 0.99f);
            _materials[key] = mat;
            return mat;
        }

        private Material CreateSolidMaterial(Color col, bool transparent)
        {
            var mat = new Material(_shader);
            if (mat.HasProperty("_BaseColor")) mat.SetColor("_BaseColor", col);
            if (mat.HasProperty("_Color")) mat.SetColor("_Color", col);
            if (mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness", 0.35f);
            if (transparent)
            {
                if (mat.HasProperty("_Surface")) mat.SetFloat("_Surface", 1f);
                if (mat.HasProperty("_Mode")) mat.SetFloat("_Mode", 3f);
                mat.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
                mat.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
                mat.SetInt("_ZWrite", 0);
                mat.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
                mat.renderQueue = 3000;
            }
            return mat;
        }

        public void ApplyBodyPoses(List<object> bodiesList, List<object> contactsList)
        {
            if (bodiesList != null)
            {
                int count = Mathf.Min(bodiesList.Count, _bodyTransforms.Count);
                for (int i = 0; i < count; i++)
                {
                    if (!(bodiesList[i] is List<object> pose) || pose.Count < 7) continue;
                    Vector3 p = MjPosToUnity(
                        SimpleJson.AsDouble(pose[0]),
                        SimpleJson.AsDouble(pose[1]),
                        SimpleJson.AsDouble(pose[2])
                    );
                    Quaternion q = MjQuatToUnity(
                        SimpleJson.AsDouble(pose[3], 1.0),
                        SimpleJson.AsDouble(pose[4]),
                        SimpleJson.AsDouble(pose[5]),
                        SimpleJson.AsDouble(pose[6])
                    );
                    _bodyTransforms[i].localPosition = p;
                    _bodyTransforms[i].localRotation = q;
                }
            }

            if (_floorTransform != null && ThoraxTransform != null)
            {
                const float gridPeriod = 2.0f;
                Vector3 tp = ThoraxTransform.localPosition;
                _floorTransform.localPosition = new Vector3(
                    Mathf.Round(tp.x / gridPeriod) * gridPeriod,
                    _floorY,
                    Mathf.Round(tp.z / gridPeriod) * gridPeriod
                );
            }

            if (contactsList != null)
            {
                int n = Mathf.Min(contactsList.Count, _contactIndicators.Count);
                for (int i = 0; i < n; i++)
                {
                    float force = (float)SimpleJson.AsDouble(contactsList[i], 0.0);
                    bool active = force > 0.005f;
                    _contactIndicators[i].enabled = active;
                    if (active)
                    {
                        float s = Mathf.Clamp(0.05f + force * 0.25f, 0.05f, 0.25f);
                        _contactIndicators[i].transform.localScale = Vector3.one * s;
                    }
                }
            }
        }
    }
}
