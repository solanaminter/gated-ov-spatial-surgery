import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import {
  FileText,
  Github,
  Sparkles,
  ArrowUpDown,
  FlaskConical,
  Layers,
  Cpu,
  ExternalLink,
} from 'lucide-react';
import OVCircuitTelescope from './components/OVCircuitTelescope.jsx';
import experimentData from './data/experimentData.json';

const VARIANT_ORDER = ['standard', 'qknorm', 'gated_head', 'gated_elem'];
const VARIANT_COLORS = {
  standard: '#94a3b8',
  qknorm: '#f59e0b',
  gated_head: '#38bdf8',
  gated_elem: '#10b981',
};

const FIGURES = [
  {
    src: '/figures/fig1_ood_generalization.png',
    title: 'Figure 1 · 3D Spatial Reference-Frame Composition (ID vs. OOD)',
    caption:
      'Parameter-matched (~1.62M) transformers evaluated across 3 seeds on 4–8 step ID and 10–14 step OOD trajectories with up to 3 egocentric/allocentric frame switches. Gated Attention improves 3D camera position error and reduces OOD rotation seed variance by 3.4×.',
  },
  {
    src: '/figures/fig2_ov_spectral_superposition.png',
    title: 'Figure 2 · OV-Circuit Spectral Superposition Analysis',
    caption:
      'Mean normalized singular value decay of W_OV = W_O^h W_V^h across all 32 heads × 3 seeds. Head-wise sigmoid gating compresses Participation Ratio from 16.33 to 14.60 (p = 0.00014, Cohen’s d = −18.64).',
  },
  {
    src: '/figures/fig3_causal_ablation_heatmaps.png',
    title: 'Figure 3 · Per-Head Causal Zero-Ablation Attribution',
    caption:
      'Individual zero-ablation across 4 disentangled factors (Yaw, SO(3) Rotation, Translation, Object ID). Discrete landmark identity localizes cleanly in all models, while Gated Attn (Elem) distributes continuous SO(3) causality more evenly (lower Gini: 0.544 vs 0.596, p = 0.022).',
  },
  {
    src: '/figures/fig4_surgical_yaw_patching.png',
    title: 'Figure 4 · Counterfactual Yaw-Inversion Path Patching vs. Collateral Drift',
    caption:
      'Patching top-k yaw heads from yaw-inverted counterfactual trajectories. Gated Attention reduces small-k allocentric drift (0.055–0.068 at k=1), yet Standard MHA achieves higher yaw-flip recovery across k = 1..8 (80.8% vs 55.2% at k=8).',
  },
  {
    src: '/figures/fig5_3d_trajectory_surgery.png',
    title: 'Figure 5 · Real PyTorch Top-2 Yaw-Head Path Patching (Top-Down X–Z)',
    caption:
      'Direct top-down comparison of Ground Truth, Yaw-Inverted Target GT, and top-2 yaw-patched trajectories for Standard MHA vs. Gated Attn (Elem) on Egocentric Spiral Orbit and Ego-to-Allo Frame Switch.',
  },
];

export default function App() {
  const byV = experimentData.summary.by_variant;
  const statTests = experimentData.summary.stat_tests;
  const meta = experimentData.meta;

  const [sortCol, setSortCol] = useState('ov_participation_ratio');
  const [sortAsc, setSortAsc] = useState(true);
  const [chartTab, setChartTab] = useState('patching'); // 'patching' | 'spectrum'

  // Build Recharts data for OV singular value spectrum
  const spectrumData = useMemo(() => {
    const len = byV.standard.mean_ov_spectrum.length;
    return Array.from({ length: len }, (_, i) => ({
      idx: i + 1,
      standard: byV.standard.mean_ov_spectrum[i],
      qknorm: byV.qknorm.mean_ov_spectrum[i],
      gated_head: byV.gated_head.mean_ov_spectrum[i],
      gated_elem: byV.gated_elem.mean_ov_spectrum[i],
    }));
  }, [byV]);

  // Build Recharts data for Patching recovery curve
  const patchingChartData = useMemo(() => {
    return ['1', '2', '3', '4', '6', '8'].map((k) => ({
      k: `k=${k}`,
      standard_rec: byV.standard.patching_curve[k].recovery_mean,
      qknorm_rec: byV.qknorm.patching_curve[k].recovery_mean,
      gated_head_rec: byV.gated_head.patching_curve[k].recovery_mean,
      gated_elem_rec: byV.gated_elem.patching_curve[k].recovery_mean,
    }));
  }, [byV]);

  const sortedVariants = useMemo(() => {
    const rows = VARIANT_ORDER.map((k) => ({ key: k, ...byV[k] }));
    rows.sort((a, b) => {
      const va = a.metrics[sortCol]?.mean ?? 0;
      const vb = b.metrics[sortCol]?.mean ?? 0;
      return sortAsc ? va - vb : vb - va;
    });
    return rows;
  }, [byV, sortCol, sortAsc]);

  const toggleSort = (col) => {
    if (sortCol === col) {
      setSortAsc((p) => !p);
    } else {
      setSortCol(col);
      setSortAsc(true);
    }
  };

  return (
    <div className="min-h-screen bg-[#070B14] text-slate-100">
      {/* Subtle radial top glow */}
      <div className="pointer-events-none fixed inset-x-0 top-0 h-[420px] bg-[radial-gradient(ellipse_at_top,rgba(16,185,129,0.12),transparent_65%)]" />

      {/* Top Navigation */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#070B14]/85 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-400 shadow-[0_0_10px_#10b981]" />
            <span className="font-mono text-xs font-semibold tracking-wide text-slate-200">
              gated-ov-spatial-surgery
            </span>
          </div>
          <nav className="hidden md:flex items-center gap-6 text-xs font-medium text-slate-400">
            <a href="#telescope" className="hover:text-emerald-300 transition-colors">
              3D Telescope
            </a>
            <a href="#findings" className="hover:text-emerald-300 transition-colors">
              Findings
            </a>
            <a href="#results" className="hover:text-emerald-300 transition-colors">
              Benchmarks
            </a>
            <a href="#figures" className="hover:text-emerald-300 transition-colors">
              Figures
            </a>
            <a href="#mechanism" className="hover:text-emerald-300 transition-colors">
              Mechanism
            </a>
          </nav>
          <div className="flex items-center gap-2">
            <a
              href="/paper.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/25 transition-colors"
            >
              <FileText className="w-3.5 h-3.5" />
              Paper PDF
            </a>
            <a
              href="https://github.com/solanaminter/gated-ov-spatial-surgery"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-900 text-slate-300 border border-slate-800 hover:border-slate-700 hover:text-white transition-colors"
            >
              <Github className="w-3.5 h-3.5" />
              Code
            </a>
          </div>
        </div>
      </header>

      <main className="relative max-w-6xl mx-auto px-4 sm:px-6 pt-12 pb-24 space-y-16">
        {/* Hero Header */}
        <section className="space-y-6">
          <div className="inline-flex flex-wrap items-center gap-2 px-3 py-1 rounded-full bg-slate-900/90 border border-slate-800 text-[11px] font-mono text-slate-300">
            <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
            <span>MECHANISTIC INTERPRETABILITY · 3D SE(3) SPATIAL CIRCUITS</span>
            <span className="text-slate-600">|</span>
            <span className="text-emerald-300">
              {meta.gpu_name} · 12 Runs · 3 Seeds · {meta.total_runtime_sec}s
            </span>
          </div>

          <h1 className="font-serif text-4xl sm:text-5xl lg:text-[54px] font-semibold leading-[1.08] tracking-tight text-white max-w-4xl">
            The Spectral–Causal Paradox of Gated-Attention OV Circuits on 3D Spatial Frames
          </h1>

          <p className="text-base sm:text-lg text-slate-300 max-w-3xl leading-relaxed">
            Adding head-wise sigmoid output gating after scaled dot-product attention massively
            compresses <code className="font-mono text-emerald-300 text-sm">W_OV</code> weight-space
            superposition (<span className="text-white font-semibold">p = 0.00014, d = −18.64</span>)
            and cuts OOD 3D rotation seed variance by <span className="text-white font-semibold">3.4×</span>—yet
            paradoxically <em>reduces</em> single-head and top-<em>k</em> surgical yaw-inversion
            editability by distributing non-abelian <code className="font-mono text-sky-300 text-sm">SO(3)</code>{' '}
            computation more redundantly across attenuated heads.
          </p>

          {/* 4 Headline KPI Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5 pt-2">
            <div className="glass-panel rounded-xl p-4 border border-emerald-500/20">
              <div className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                W_OV Participation Ratio
              </div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-bold font-mono text-emerald-400">
                  {byV.gated_head.metrics.ov_participation_ratio.mean.toFixed(2)}
                </span>
                <span className="text-xs font-mono text-slate-400">
                  vs {byV.standard.metrics.ov_participation_ratio.mean.toFixed(2)} Std
                </span>
              </div>
              <div className="mt-1 text-[11px] text-emerald-300/80 font-mono">
                p = 0.00014 · Cohen’s d = −18.64
              </div>
            </div>

            <div className="glass-panel rounded-xl p-4 border border-sky-500/20">
              <div className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                OOD Rotation Seed Variance
              </div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-bold font-mono text-sky-400">±0.24°</span>
                <span className="text-xs font-mono text-slate-400">vs ±0.82° Std</span>
              </div>
              <div className="mt-1 text-[11px] text-sky-300/80 font-mono">
                3.4× tighter across seeds (Gated-Elem)
              </div>
            </div>

            <div className="glass-panel rounded-xl p-4 border border-rose-500/20">
              <div className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                Top-8 Yaw Patch Recovery
              </div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-bold font-mono text-rose-400">55.2%</span>
                <span className="text-xs font-mono text-slate-400">vs 80.8% Std</span>
              </div>
              <div className="mt-1 text-[11px] text-rose-300/80 font-mono">
                Spectral rank ≠ causal localizability
              </div>
            </div>

            <div className="glass-panel rounded-xl p-4 border border-purple-500/20">
              <div className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                Landmark ID Collateral Drop
              </div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-bold font-mono text-purple-300">0.000%</span>
                <span className="text-xs font-mono text-slate-400">across k = 1..8</span>
              </div>
              <div className="mt-1 text-[11px] text-purple-300/80 font-mono">
                Token-0 semantic memory is orthogonal
              </div>
            </div>
          </div>
        </section>

        {/* VIRAL HERO CENTERPIECE: Three.js OV-Circuit Telescope */}
        <section id="telescope" className="scroll-mt-20 space-y-3">
          <OVCircuitTelescope telescopeData={experimentData.telescope} />
        </section>

        {/* Interactive Charts Section */}
        <section id="findings" className="scroll-mt-20 space-y-5">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white">
                Interactive Spectral & Causal Curves
              </h2>
              <p className="text-sm text-slate-400 mt-1">
                Direct 3-seed measurements from all 12 parameter-matched (~1.624M) transformers.
              </p>
            </div>
            <div className="flex items-center gap-1.5 bg-slate-900/80 p-1 rounded-xl border border-slate-800">
              <button
                onClick={() => setChartTab('patching')}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  chartTab === 'patching'
                    ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                Yaw-Patching Recovery (k=1..8)
              </button>
              <button
                onClick={() => setChartTab('spectrum')}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  chartTab === 'spectrum'
                    ? 'bg-sky-500/20 text-sky-300 border border-sky-500/30'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                W_OV Singular Spectrum (σ₁..σ₂₄)
              </button>
            </div>
          </div>

          <div className="glass-panel rounded-2xl p-5 border border-slate-800/80 h-[360px]">
            {chartTab === 'patching' ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={patchingChartData} margin={{ top: 12, right: 24, left: 4, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="k" stroke="#94a3b8" tick={{ fontSize: 12 }} />
                  <YAxis
                    stroke="#94a3b8"
                    tick={{ fontSize: 12 }}
                    unit="%"
                    domain={[0, 90]}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '10px',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Line
                    type="monotone"
                    dataKey="standard_rec"
                    name="Standard MHA"
                    stroke={VARIANT_COLORS.standard}
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="qknorm_rec"
                    name="Standard + QK-Norm"
                    stroke={VARIANT_COLORS.qknorm}
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="gated_head_rec"
                    name="Gated Attn (Head)"
                    stroke={VARIANT_COLORS.gated_head}
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="gated_elem_rec"
                    name="Gated Attn (Elem)"
                    stroke={VARIANT_COLORS.gated_elem}
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={spectrumData} margin={{ top: 12, right: 24, left: 4, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="idx"
                    stroke="#94a3b8"
                    tick={{ fontSize: 12 }}
                    label={{ value: 'Singular Value Index k', position: 'insideBottom', offset: -4, fill: '#64748b', fontSize: 11 }}
                  />
                  <YAxis stroke="#94a3b8" tick={{ fontSize: 12 }} domain={[0.2, 1.02]} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '10px',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Line type="monotone" dataKey="standard" name="Standard MHA (PR=16.33)" stroke={VARIANT_COLORS.standard} strokeWidth={2.4} dot={false} />
                  <Line type="monotone" dataKey="qknorm" name="Standard + QK-Norm (PR=15.99)" stroke={VARIANT_COLORS.qknorm} strokeWidth={2.4} dot={false} />
                  <Line type="monotone" dataKey="gated_head" name="Gated Attn Head (PR=14.60)" stroke={VARIANT_COLORS.gated_head} strokeWidth={2.6} dot={false} />
                  <Line type="monotone" dataKey="gated_elem" name="Gated Attn Elem (PR=15.08)" stroke={VARIANT_COLORS.gated_elem} strokeWidth={2.6} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </section>

        {/* Sortable Results Table */}
        <section id="results" className="scroll-mt-20 space-y-5">
          <div>
            <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white">
              3-Seed Benchmark & Circuit Metrics
            </h2>
            <p className="text-sm text-slate-400 mt-1">
              Click any column header to sort. All architectures are parameter-matched within 0.03%.
            </p>
          </div>

          <div className="glass-panel rounded-2xl overflow-hidden border border-slate-800/80">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950/70 border-b border-slate-800 text-slate-400 font-mono uppercase">
                  <tr>
                    <th className="px-4 py-3.5">Architecture</th>
                    {[
                      { id: 'ood_geodesic_deg', label: 'OOD Geo (°) ↓' },
                      { id: 'ood_cam_pos_err', label: 'OOD Pos (m) ↓' },
                      { id: 'ov_participation_ratio', label: 'OV PR ↓' },
                      { id: 'ov_effective_rank', label: 'OV erank ↓' },
                      { id: 'ablation_gini', label: 'Abl Gini ↑' },
                      { id: 'patch_k2_recovery', label: 'Patch@2 Rec ↑' },
                      { id: 'patch_k2_allo_drift', label: 'Allo Drift ↓' },
                      { id: 'patch_k2_selectivity', label: 'Selectivity ↑' },
                    ].map((col) => (
                      <th
                        key={col.id}
                        onClick={() => toggleSort(col.id)}
                        className="px-3 py-3.5 cursor-pointer hover:text-white select-none whitespace-nowrap"
                      >
                        <span className="inline-flex items-center gap-1">
                          {col.label}
                          <ArrowUpDown className="w-3 h-3 opacity-50" />
                        </span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono">
                  {sortedVariants.map((row) => {
                    const m = row.metrics;
                    return (
                      <tr key={row.key} className="hover:bg-slate-900/50 transition-colors">
                        <td className="px-4 py-3.5 font-sans font-medium text-white whitespace-nowrap">
                          <span
                            className="inline-block w-2.5 h-2.5 rounded-full mr-2"
                            style={{ backgroundColor: VARIANT_COLORS[row.key] }}
                          />
                          {row.label}
                          <span className="block text-[10px] font-mono text-slate-500 ml-4">
                            {Math.round(m.n_params.mean).toLocaleString()} params
                          </span>
                        </td>
                        <td className="px-3 py-3.5 text-slate-200">
                          {m.ood_geodesic_deg.mean.toFixed(2)} ± {m.ood_geodesic_deg.std.toFixed(2)}
                        </td>
                        <td className="px-3 py-3.5 text-slate-200">
                          {m.ood_cam_pos_err.mean.toFixed(3)} ± {m.ood_cam_pos_err.std.toFixed(3)}
                        </td>
                        <td className="px-3 py-3.5 font-semibold text-emerald-300">
                          {m.ov_participation_ratio.mean.toFixed(2)} ± {m.ov_participation_ratio.std.toFixed(2)}
                        </td>
                        <td className="px-3 py-3.5 text-sky-300">
                          {m.ov_effective_rank.mean.toFixed(2)} ± {m.ov_effective_rank.std.toFixed(2)}
                        </td>
                        <td className="px-3 py-3.5 text-slate-200">
                          {m.ablation_gini.mean.toFixed(3)} ± {m.ablation_gini.std.toFixed(3)}
                        </td>
                        <td className="px-3 py-3.5 text-slate-200">
                          {m.patch_k2_recovery.mean.toFixed(1)}%
                        </td>
                        <td className="px-3 py-3.5 text-slate-200">
                          {m.patch_k2_allo_drift.mean.toFixed(4)}
                        </td>
                        <td className="px-3 py-3.5 text-slate-200">
                          {m.patch_k2_selectivity.mean.toFixed(2)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Statistical Significance Strip */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
            {[
              {
                title: 'Gated-Head vs Standard · OV PR',
                stat: statTests.gated_head_vs_standard.ov_participation_ratio,
                accent: 'text-emerald-300',
              },
              {
                title: 'Gated-Elem vs Standard · OV PR',
                stat: statTests.gated_elem_vs_standard.ov_participation_ratio,
                accent: 'text-sky-300',
              },
              {
                title: 'Gated-Elem vs Standard · Ablation Gini',
                stat: statTests.gated_elem_vs_standard.ablation_gini,
                accent: 'text-rose-300',
              },
            ].map((item) => (
              <div
                key={item.title}
                className="glass-panel rounded-xl p-4 border border-slate-800/80 font-mono text-xs"
              >
                <div className="text-slate-400 text-[11px]">{item.title}</div>
                <div className={`text-lg font-bold mt-1 ${item.accent}`}>
                  Δ = {item.stat.diff > 0 ? '+' : ''}
                  {item.stat.diff.toFixed(3)} · p = {item.stat.p_value.toFixed(5)}
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">
                  Welch’s t = {item.stat.t_stat.toFixed(2)} · Cohen’s d = {item.stat.cohen_d.toFixed(2)}
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Mechanism & Methodology Section */}
        <section id="mechanism" className="scroll-mt-20 grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="glass-panel rounded-2xl p-6 border border-slate-800/80 space-y-3">
            <div className="flex items-center gap-2 text-emerald-400 text-xs font-mono uppercase tracking-wider">
              <FlaskConical className="w-4 h-4" />
              Why the Spectral–Causal Paradox Happens
            </div>
            <h3 className="font-serif text-xl font-semibold text-white">
              Multiplicative Gate Attenuation vs. Linear OV Rank
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              In Gated Attention, each head’s output is modulated by{' '}
              <code className="font-mono text-emerald-300 text-xs">
                Y_h(x) = σ(W_g^h x) ⊙ SDPA_h(x)
              </code>
              . Across our 3 seeds, Gated-Head converges to a mean gate activation of{' '}
              <strong className="text-white">0.398</strong> (Gated-Elem: <strong className="text-white">0.489</strong>,
              with 7.4% of elements &lt; 0.1). Down-scaling each head acts as an implicit regularizer
              that compresses each head’s linear <code className="font-mono text-xs">W_OV</code>{' '}
              subspace (reducing collateral translation drift at small <em>k</em> and cutting OOD
              variance by 3.4×), while spreading continuous non-abelian{' '}
              <code className="font-mono text-xs">SO(3)</code> composition redundantly across more
              heads and into the input-dependent gate pathway itself.
            </p>
          </div>

          <div className="glass-panel rounded-2xl p-6 border border-slate-800/80 space-y-3">
            <div className="flex items-center gap-2 text-sky-400 text-xs font-mono uppercase tracking-wider">
              <Layers className="w-4 h-4" />
              Experimental Protocol & Limitations
            </div>
            <h3 className="font-serif text-xl font-semibold text-white">
              Non-Commutative SE(3) Benchmark & Scope
            </h3>
            <p className="text-sm text-slate-300 leading-relaxed">
              We train 12 causal RoPE transformers (6,000 train / 1,200 ID / 1,200 OOD sequences;
              seeds 42, 137, 2026) to track intrinsic egocentric (<code className="font-mono text-xs">R_t = R_&#123;t-1&#125; R_Δ</code>)
              vs. extrinsic allocentric (<code className="font-mono text-xs">R_t = R_Δ R_&#123;t-1&#125;</code>)
              rotations, 3D translations, unseen-camera relative coordinates, and Token-0 landmark
              identity. Limitations: our controlled models are ~1.62M parameters on synthetic
              kinematics; scaling to billion-parameter vision-language checkpoints and testing{' '}
              <em>joint gate + OV</em> surgical patching are natural next steps.
            </p>
          </div>
        </section>

        {/* Publication Figures Gallery */}
        <section id="figures" className="scroll-mt-20 space-y-6">
          <div>
            <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-white">
              Publication Figures (300 DPI)
            </h2>
            <p className="text-sm text-slate-400 mt-1">
              All plots are generated directly from{' '}
              <code className="font-mono text-xs text-slate-300">results/experiment_results.json</code>.
            </p>
          </div>
          <div className="space-y-6">
            {FIGURES.map((fig) => (
              <figure
                key={fig.src}
                className="glass-panel rounded-2xl overflow-hidden border border-slate-800/80"
              >
                <div className="bg-white p-3 sm:p-5">
                  <img
                    src={fig.src}
                    alt={fig.title}
                    className="w-full h-auto rounded-lg"
                    loading="lazy"
                  />
                </div>
                <figcaption className="px-5 py-4 border-t border-slate-800/80">
                  <div className="text-sm font-semibold text-white">{fig.title}</div>
                  <p className="text-xs text-slate-400 mt-1 leading-relaxed">{fig.caption}</p>
                </figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Paper & Reproducibility Footer Card */}
        <section className="glass-panel rounded-2xl p-6 sm:p-8 border border-emerald-500/20 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-6">
          <div className="space-y-2 max-w-2xl">
            <div className="inline-flex items-center gap-2 text-xs font-mono text-emerald-400">
              <Cpu className="w-4 h-4" />
              FULL ACADEMIC PAPER & REPRODUCIBLE MODAL GPU CODE
            </div>
            <h3 className="font-serif text-2xl font-semibold text-white">
              Read the 7-Page LaTeX Paper or Reproduce on Modal A10G
            </h3>
            <p className="text-sm text-slate-300">
              Run <code className="font-mono text-xs text-emerald-300">modal run modal_run.py</code>{' '}
              to reproduce all 12 GPU runs, OV spectral metrics, causal ablation sweeps, and Three.js
              trajectory exports in ~12 minutes.
            </p>
          </div>
          <div className="flex flex-wrap gap-3 shrink-0">
            <a
              href="/paper.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-sm font-semibold bg-emerald-500 text-slate-950 hover:bg-emerald-400 transition-colors"
            >
              <FileText className="w-4 h-4" />
              Open Paper PDF
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
            <a
              href="https://github.com/solanaminter/gated-ov-spatial-surgery"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-sm font-semibold bg-slate-800 text-white hover:bg-slate-700 border border-slate-700 transition-colors"
            >
              <Github className="w-4 h-4" />
              GitHub Repo
            </a>
          </div>
        </section>
      </main>
    </div>
  );
}
