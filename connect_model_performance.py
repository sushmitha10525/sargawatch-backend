from pathlib import Path

path = Path(r"C:\sargawatch\sargawatch-frontend\src\dashboards\admin\AdminDashboard.jsx")
text = path.read_text(encoding="utf-8")

old_state = '''const [modelAccuracy, setModelAccuracy] =
  useState(94.8);'''

new_state = '''const [modelAccuracy, setModelAccuracy] =
  useState(null);

const [modelPrecision, setModelPrecision] =
  useState(null);

const [modelRecall, setModelRecall] =
  useState(null);

const [modelF1, setModelF1] =
  useState(null);

const [modelPerformanceLoading, setModelPerformanceLoading] =
  useState(true);

const [modelPerformanceError, setModelPerformanceError] =
  useState("");'''

if old_state not in text:
    raise SystemExit("STOP: Model accuracy state pattern was not found. No changes made.")

text = text.replace(old_state, new_state, 1)

anchor = '''const [training, setTraining] =
  useState(false);'''

performance_effect = '''const [training, setTraining] =
  useState(false);

useEffect(() => {
  const loadModelPerformance = async () => {
    setModelPerformanceLoading(true);
    setModelPerformanceError("");

    try {
      const response = await axios.get(
        `${API_BASE}/api/ml-bloom/performance`,
        {
          headers: {
            Authorization: `Bearer ${localStorage.getItem("token")}`,
          },
        }
      );

      const performance = response.data?.validation;

      if (!response.data?.success || !performance) {
        throw new Error("Model performance data is not available.");
      }

      setModelPrecision(
        Number.isFinite(Number(performance.data?.precision))
          ? Number(performance.data.precision) * 100
          : null
      );

      setModelRecall(
        Number.isFinite(Number(performance.data?.recall))
          ? Number(performance.data.recall) * 100
          : null
      );

      setModelF1(
        Number.isFinite(Number(performance.data?.f1))
          ? Number(performance.data.f1) * 100
          : null
      );

      setModelAccuracy(null);
    } catch (error) {
      console.error("Failed to load model performance:", error);
      setModelPerformanceError(
        error.response?.data?.message ||
        error.message ||
        "Failed to load model performance."
      );
    } finally {
      setModelPerformanceLoading(false);
    }
  };

  loadModelPerformance();
}, []);'''

if anchor not in text:
    raise SystemExit("STOP: Model training state pattern was not found. No changes made.")

text = text.replace(anchor, performance_effect, 1)

replacements = [
    (
        '<strong>{modelAccuracy}%</strong>',
        '''<strong>
  {modelPerformanceLoading
    ? "Loading..."
    : modelAccuracy === null
      ? "Not available"
      : `${modelAccuracy.toFixed(1)}%`}
</strong>'''
    ),
    (
        '<strong>94.8%</strong>',
        '''<strong>
  {modelPerformanceLoading
    ? "Loading..."
    : modelAccuracy === null
      ? "Not available"
      : `${modelAccuracy.toFixed(1)}%`}
</strong>'''
    ),
    (
        '<strong>93.2%</strong>',
        '''<strong>
  {modelPerformanceLoading
    ? "Loading..."
    : modelPrecision === null
      ? "Not available"
      : `${modelPrecision.toFixed(1)}%`}
</strong>'''
    ),
    (
        '<strong>92.7%</strong>',
        '''<strong>
  {modelPerformanceLoading
    ? "Loading..."
    : modelRecall === null
      ? "Not available"
      : `${modelRecall.toFixed(1)}%`}
</strong>'''
    ),
    (
        '<strong>93.0%</strong>',
        '''<strong>
  {modelPerformanceLoading
    ? "Loading..."
    : modelF1 === null
      ? "Not available"
      : `${modelF1.toFixed(1)}%`}
</strong>'''
    ),
]

for old, new in replacements:
    if old in text:
        text = text.replace(old, new, 1)

path.write_text(text, encoding="utf-8")

print("Model Performance backend connection completed.")