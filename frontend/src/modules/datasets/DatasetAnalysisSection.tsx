import { useEffect, useMemo, useRef, useState } from 'react';

import { getDatasetAnalysis, pollDatasetAnalysis, type DatasetAnalysis, type TopomapSeries } from '../../shared/api/dataset';
import { BarChart, type BarChartGroup, type BarChartSeries } from '../../shared/components/BarChart';
import { Heatmap } from '../../shared/components/Heatmap';
import { HorizontalBars, type HorizontalBarItem } from '../../shared/components/HorizontalBars';
import { LineChart, type LineChartSeries } from '../../shared/components/LineChart';
import { StatTile } from '../../shared/components/StatTile';
import { TopomapCanvas } from '../../shared/components/TopomapCanvas';
import { assignCategoricalColors, colorForIndex, SEQUENTIAL_HIGH, SEQUENTIAL_LOW } from '../../shared/chartColors';
import { SubjectPickerModal } from './SubjectPickerModal';
import { TopomapGridExport } from './TopomapGridExport';

export function DatasetAnalysisSection({ datasetName, subjects }: { datasetName: string; subjects: number[] | null }): JSX.Element {
  const [analysis, setAnalysis] = useState<DatasetAnalysis | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true); // true only until the very first response
  const [refetching, setRefetching] = useState<boolean>(false);
  // null = "whatever this dataset's own default subject is" - only ever
  // becomes an explicit array once the user actually applies a selection in
  // the subject picker (see SubjectPickerModal), so the very first load
  // never fires a second, redundant request just to "confirm" the default.
  const [selectedSubjects, setSelectedSubjects] = useState<number[] | null>(null);
  const [showSubjectPicker, setShowSubjectPicker] = useState<boolean>(false);
  const [attempt, setAttempt] = useState<number>(0);
  const forceRefreshRef = useRef<boolean>(false);
  const hasLoadedRef = useRef<boolean>(false);
  const subjectsKey = selectedSubjects === null ? null : selectedSubjects.join(',');

  useEffect(() => {
    let cancelled = false;
    const forceRefresh = forceRefreshRef.current;
    forceRefreshRef.current = false;
    const isFirst = !hasLoadedRef.current;

    if (isFirst) setLoading(true);
    else setRefetching(true);

    (async () => {
      try {
        const accepted = await getDatasetAnalysis(datasetName, selectedSubjects, forceRefresh);
        const status = await pollDatasetAnalysis(accepted.task_id);
        if (cancelled) return;
        if (status.status === 'SUCCESS' && status.result) {
          hasLoadedRef.current = true;
          setAnalysis(status.result);
          setError(null);
        } else {
          setError(status.error ?? 'Failed to analyze dataset');
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to analyze dataset');
      } finally {
        if (!cancelled) {
          setLoading(false);
          setRefetching(false);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
    // selectedSubjects is tracked through subjectsKey (its content), so
    // re-applying the same selection as a new array doesn't refetch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetName, subjectsKey, attempt]);

  function retry(): void {
    setAttempt((n) => n + 1);
  }

  function refresh(): void {
    forceRefreshRef.current = true;
    setAttempt((n) => n + 1);
  }

  if (loading) {
    return (
      <div className="dataset-analysis dataset-analysis--loading">
        <div className="dataset-analysis__spinner" />
        <p>Computing a real signal profile - this loads actual EEG data, so it can take up to a minute.</p>
      </div>
    );
  }

  if (!analysis) {
    return (
      <div className="dataset-analysis dataset-analysis--error">
        <p className="fragment-builder__message--error">{error}</p>
        <button type="button" onClick={retry}>
          Retry
        </button>
      </div>
    );
  }

  // Reflects whatever's actually loaded until the user applies an explicit
  // selection - see selectedSubjects's own comment.
  const effectiveSubjects = selectedSubjects ?? analysis.sample.subjects;
  const candidateSubjects = subjects ?? effectiveSubjects;
  const subjectsSummary = effectiveSubjects.length <= 4 ? effectiveSubjects.join(', ') : `${effectiveSubjects.length} subjects`;

  return (
    <div className="dataset-analysis">
      <div className="dataset-analysis__sticky-bar">
        <div className="dataset-analysis__subjects-row">
          <button type="button" className="dataset-analysis__subject-picker-btn" onClick={() => setShowSubjectPicker(true)}>
            Subjects: {subjectsSummary}
          </button>
          {refetching && <span className="dataset-analysis__refetch-spinner" title="Loading the selected subjects..." />}
          <button type="button" className="dataset-analysis__refresh" onClick={refresh} title="Reload this selection's data and recompute everything, bypassing the cache">
            Refresh
          </button>
        </div>
        <p className="dataset-analysis__sample-caption">
          Subjects: {analysis.sample.subjects.join(', ')}
          {analysis.sample.session ? ` · session ${analysis.sample.session}` : ''} · {analysis.sample.n_trials} trials ·{' '}
          {analysis.sample.n_channels} channels · {analysis.sample.sfreq} Hz
        </p>
        {error && <p className="fragment-builder__message--error">{error}</p>}
      </div>

      <div className={refetching ? 'dataset-analysis__body dataset-analysis__body--refetching' : 'dataset-analysis__body'}>
        <DatasetAnalysisCharts analysis={analysis} datasetName={datasetName} subjects={subjects} effectiveSubjects={effectiveSubjects} />
      </div>

      {showSubjectPicker && (
        <SubjectPickerModal
          candidateSubjects={candidateSubjects}
          selectedSubjects={effectiveSubjects}
          onApply={setSelectedSubjects}
          onClose={() => setShowSubjectPicker(false)}
        />
      )}
    </div>
  );
}

function DatasetAnalysisCharts({
  analysis,
  datasetName,
  subjects,
  effectiveSubjects,
}: {
  analysis: DatasetAnalysis;
  datasetName: string;
  subjects: number[] | null;
  effectiveSubjects: number[];
}): JSX.Element {
  const { sample, quality, power_spectrum: powerSpectrum, band_power: bandPower, erds, connectivity, spatial, entropy, topomap } = analysis;
  const classColors = assignCategoricalColors(sample.class_names);
  const [showGridExport, setShowGridExport] = useState<boolean>(false);

  const psdSeries: LineChartSeries[] = sample.class_names.map((label) => ({
    name: label,
    color: classColors.get(label) ?? '#888',
    points: powerSpectrum.freqs.map((f, i) => ({ x: f, y: powerSpectrum.per_class[label]?.[i] ?? 0 })),
  }));

  const classSeries: BarChartSeries[] = sample.class_names.map((label) => ({
    key: label,
    name: label,
    color: classColors.get(label) ?? '#888',
  }));
  const bandGroups: BarChartGroup[] = bandPower.bands.map((band) => ({
    label: band,
    values: Object.fromEntries(sample.class_names.map((label) => [label, (bandPower.per_class[label]?.[band] ?? 0) * 100])),
  }));

  const classDistributionItems: HorizontalBarItem[] = sample.class_names.map((label) => ({
    label,
    value: quality.class_counts[label] ?? 0,
    color: classColors.get(label) ?? '#888',
  }));

  const entropyItems: HorizontalBarItem[] = sample.class_names.map((label) => ({
    label,
    value: entropy.per_class[label] ?? 0,
    color: classColors.get(label) ?? '#888',
  }));

  const spatialColor = colorForIndex(0);
  const spatialItems: HorizontalBarItem[] = spatial.channel_names
    .map((label, i) => ({ label, value: spatial.power[i] ?? 0, color: spatialColor }))
    .sort((a, b) => b.value - a.value);

  const erdsGroups: BarChartGroup[] | null = erds
    ? erds.bands.map((band) => ({
        label: band,
        values: Object.fromEntries(sample.class_names.map((label) => [label, erds.per_class[label]?.[band] ?? 0])),
      }))
    : null;

  return (
    <>
      <div className="dataset-analysis__stats">
        <StatTile label="Trials" value={String(sample.n_trials)} hint={quality.n_bad_trials > 0 ? `${quality.n_bad_trials} flagged` : 'none flagged'} />
        <StatTile label="Channels" value={String(sample.n_channels)} hint={quality.n_bad_channels > 0 ? `${quality.n_bad_channels} flat` : 'all active'} />
        <StatTile label="Sampling rate" value={`${sample.sfreq} Hz`} />
        <StatTile label="Classes" value={String(sample.class_names.length)} hint={`${Math.round(quality.class_balance * 100)}% balanced`} />
      </div>

      <div className="dataset-analysis__block">
        <h3>Class distribution</h3>
        <HorizontalBars items={classDistributionItems} format={(v) => String(v)} />
      </div>

      <div className="dataset-analysis__block">
        <h3>Power spectrum</h3>
        <p className="dataset-analysis__block-hint">Mean power per class, averaged across trials and channels.</p>
        <LineChart series={psdSeries} height={220} xLabel="Hz" yFormat={(v) => `${v.toFixed(0)} dB`} />
      </div>

      <div className="dataset-analysis__block">
        <h3>Band power profile</h3>
        <p className="dataset-analysis__block-hint">Share of total power (0.5-50 Hz) in each classic EEG band, per class.</p>
        <BarChart groups={bandGroups} series={classSeries} height={220} yFormat={(v) => `${v.toFixed(0)}%`} />
      </div>

      <div className="dataset-analysis__block">
        <h3>ERD/ERS</h3>
        {erdsGroups && erds ? (
          <>
            <p className="dataset-analysis__block-hint">
              % change in band power from a baseline period ({erds.baseline_window[0]}-{erds.baseline_window[1]}s) to the task period (
              {erds.active_window[0]}-{erds.active_window[1]}s), per class. Negative (ERD) = the band got weaker during the task; positive
              (ERS) = it got stronger.
            </p>
            <BarChart groups={erdsGroups} series={classSeries} height={240} yFormat={(v) => `${v.toFixed(0)}%`} diverging />
          </>
        ) : (
          <p className="dataset-analysis__block-hint">Not available - this sample has no captured pre-task baseline period to compare against.</p>
        )}
      </div>

      <div className="dataset-analysis__block">
        <div className="dataset-analysis__block-header">
          <h3>Scalp topography</h3>
          <button type="button" className="dataset-analysis__refresh" onClick={() => setShowGridExport(true)}>
            Export grid...
          </button>
        </div>
        <p className="dataset-analysis__block-hint">
          Animated 8-30 Hz power across the scalp over the trial window, per class (plus all classes combined) - the spatial view of the
          ERD/ERS story above.
        </p>
        {topomap ? (
          <TopomapBlock topomap={topomap} classNames={sample.class_names} classColors={classColors} />
        ) : (
          <p className="dataset-analysis__block-hint">Not available - couldn't derive electrode positions for this dataset.</p>
        )}
        {showGridExport && (
          <TopomapGridExport
            datasetName={datasetName}
            subjects={subjects}
            classNames={sample.class_names}
            initialSubjects={effectiveSubjects}
            onClose={() => setShowGridExport(false)}
          />
        )}
      </div>

      <div className="dataset-analysis__block">
        <h3>Spatial power map</h3>
        <p className="dataset-analysis__block-hint">Mean power in the 8-30 Hz band (typical motor-imagery range), ranked by channel.</p>
        <HorizontalBars items={spatialItems} format={(v) => v.toFixed(2)} maxHeight={280} />
      </div>

      <div className="dataset-analysis__block">
        <h3>Channel connectivity</h3>
        <p className="dataset-analysis__block-hint">Mean pairwise correlation between channels across all trials.</p>
        <Heatmap labels={connectivity.channel_names} matrix={connectivity.matrix} />
      </div>

      <div className="dataset-analysis__block">
        <h3>Signal complexity</h3>
        <p className="dataset-analysis__block-hint">
          Spectral entropy per class - higher means power is spread evenly across frequencies (less structured); lower means it's concentrated
          in a few frequencies (e.g. a strong rhythm).
        </p>
        <HorizontalBars items={entropyItems} format={(v) => v.toFixed(2)} />
      </div>
    </>
  );
}

const LOOP_SECONDS = 6; // real-world seconds for one full sweep across [tMin, tMax] while playing

interface TopomapTile {
  key: string;
  label: string;
  color: string;
  frames: number[][];
}

function TopomapBlock({
  topomap,
  classNames,
  classColors,
}: {
  topomap: TopomapSeries;
  classNames: string[];
  classColors: Map<string, string>;
}): JSX.Element {
  const tiles: TopomapTile[] = useMemo(
    () => [
      ...classNames.map((label) => ({ key: label, label, color: classColors.get(label) ?? '#888', frames: topomap.per_class[label] ?? [] })),
      { key: '__combined__', label: 'All classes', color: '#898781', frames: topomap.combined },
    ],
    [classNames, classColors, topomap],
  );

  const frameMidpoints = useMemo(() => topomap.t_starts.map((s, i) => (s + topomap.t_ends[i]) / 2), [topomap]);
  const tMin = topomap.t_starts[0] ?? 0;
  const tMax = topomap.t_ends[topomap.t_ends.length - 1] ?? tMin + 1;

  // One domain shared by every tile - so switching which one you're looking
  // at, or scrubbing through time, never rescales the color legend; the
  // same color always means the same power.
  const domain: [number, number] = useMemo(() => {
    const all = tiles.flatMap((tile) => tile.frames.flatMap((frame) => frame));
    return all.length > 0 ? [Math.min(...all), Math.max(...all)] : [0, 1];
  }, [tiles]);

  const [currentTime, setCurrentTime] = useState<number>(frameMidpoints[0] ?? 0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [lowColor, setLowColor] = useState<string>(SEQUENTIAL_LOW);
  const [highColor, setHighColor] = useState<string>(SEQUENTIAL_HIGH);

  const rafRef = useRef<number | null>(null);
  const lastTsRef = useRef<number | null>(null);

  // A single shared clock driving every tile at once (rather than each
  // tile animating independently) - see TopomapCanvas's own doc comment:
  // it only interpolates and paints whatever `currentTime` it's given, so
  // this is the one place playback actually happens. requestAnimationFrame
  // means the *displayed* smoothness is a pure client-side concern, fully
  // decoupled from how many discrete frames the backend computed - see the
  // PR discussion on why that split is the point of rendering this on the
  // frontend at all instead of shipping pre-rendered images.
  useEffect(() => {
    if (!playing) {
      lastTsRef.current = null;
      return;
    }
    function tick(ts: number): void {
      if (lastTsRef.current === null) lastTsRef.current = ts;
      const dt = (ts - lastTsRef.current) / 1000;
      lastTsRef.current = ts;
      const span = tMax - tMin || 1;
      setCurrentTime((t) => {
        const next = t + (dt / LOOP_SECONDS) * span;
        return next > tMax ? tMin + ((next - tMin) % span) : next;
      });
      rafRef.current = requestAnimationFrame(tick);
    }
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [playing, tMin, tMax]);

  const tileRefs = useRef<Map<string, HTMLCanvasElement | null>>(new Map());

  function exportImage(): void {
    const size = 150;
    const labelHeight = 20;
    const gap = 10;
    const canvas = document.createElement('canvas');
    canvas.width = tiles.length * size + (tiles.length - 1) * gap;
    canvas.height = size + labelHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#242424';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.font = '12px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center';
    tiles.forEach((tile, i) => {
      const x = i * (size + gap);
      const tileCanvas = tileRefs.current.get(tile.key);
      ctx.fillStyle = tile.color;
      ctx.fillText(tile.label, x + size / 2, 14);
      if (tileCanvas) ctx.drawImage(tileCanvas, x, labelHeight);
    });
    const link = document.createElement('a');
    link.download = `topomap-t${currentTime.toFixed(2)}s.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  }

  return (
    <div className="topomap-block">
      <div className="topomap-block__row">
        {tiles.map((tile) => (
          <TopomapCanvas
            key={tile.key}
            ref={(node) => tileRefs.current.set(tile.key, node)}
            channelNames={topomap.channel_names}
            positions={topomap.positions}
            frames={tile.frames}
            frameMidpoints={frameMidpoints}
            currentTime={currentTime}
            domain={domain}
            lowColor={lowColor}
            highColor={highColor}
            label={tile.label}
            labelColor={tile.color}
          />
        ))}
      </div>

      <div className="topomap-block__controls">
        <button type="button" className="topomap-block__play" onClick={() => setPlaying((p) => !p)} title={playing ? 'Pause' : 'Play'}>
          {playing ? '❚❚' : '▶'}
        </button>
        <input
          type="range"
          min={tMin}
          max={tMax}
          step={0.01}
          value={currentTime}
          onChange={(event) => {
            setPlaying(false);
            setCurrentTime(Number(event.target.value));
          }}
          className="topomap-block__scrubber"
        />
        <input
          type="number"
          className="topomap-block__time-input"
          value={Number(currentTime.toFixed(2))}
          step={0.05}
          min={tMin}
          max={tMax}
          onChange={(event) => {
            const next = Number(event.target.value);
            if (!Number.isNaN(next)) {
              setPlaying(false);
              setCurrentTime(Math.max(tMin, Math.min(tMax, next)));
            }
          }}
        />
        <span className="topomap-block__time-unit">s{currentTime < 0 ? ' (baseline)' : ' (task)'}</span>
      </div>

      <div className="topomap-block__footer">
        <div className="topomap-block__legend">
          <span className="topomap-block__legend-label">{domain[0].toFixed(2)}</span>
          <span className="topomap-block__legend-bar" style={{ background: `linear-gradient(to right, ${lowColor}, ${highColor})` }} />
          <span className="topomap-block__legend-label">{domain[1].toFixed(2)}</span>
        </div>

        <label className="topomap-block__color-picker">
          Low
          <input type="color" value={lowColor} onChange={(event) => setLowColor(event.target.value)} />
        </label>
        <label className="topomap-block__color-picker">
          High
          <input type="color" value={highColor} onChange={(event) => setHighColor(event.target.value)} />
        </label>

        <button type="button" onClick={exportImage} className="topomap-block__export">
          Export image
        </button>
      </div>
    </div>
  );
}
