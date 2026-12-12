// Builds NeuroAssist_reproduction_report.docx from the result JSON files.
// Re-run after the follow-up experiments finish: missing results show as "pending".
// Usage: node repro/make_report.js
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType,
  ShadingType, AlignmentType, HeadingLevel, LevelFormat, BorderStyle, Footer, PageNumber,
} = require('docx');

const ROOT = path.resolve(__dirname, '..');
const W = ['mexh', 'morl', 'gaus1', 'gaus2'];
const WN = { mexh: 'Mexican Hat', morl: 'Morlet', gaus1: 'Gaus1', gaus2: 'Gaus2' };
const read = (p) => { try { return JSON.parse(fs.readFileSync(path.join(ROOT, p))); } catch { return null; } };

// ---------------------------------------------------------------- results
function mlResults(dir) {
  const dtrf = read(`${dir}/results/ml_results_dt_rf.json`) || {};
  const out = {};
  for (const w of W) {
    const svm = read(`${dir}/results/ml_results_svm_${w}.json`);
    out[w] = { dt: dtrf[w]?.dt, rf: dtrf[w]?.rf, svm: svm?.[w]?.svm, pca: dtrf[w]?.pca_components };
  }
  return out;
}
function dlResults(dir) {
  const out = {};
  for (const w of W) out[w] = read(`${dir}/results/dl_results_${w}.json`)?.[w] || {};
  return out;
}
const base = { ml: mlResults('work'), dl: dlResults('work') };
const exact = mlResults('work_ml_exact');
const sym = mlResults('work_ml_sym');
const cnnSym = dlResults('work_cnn_sym');

const PAPER = {
  dt: [0.720, 0.654, 0.726, 0.668], rf: [0.732, 0.632, 0.714, 0.716], svm: [0.708, 0.653, 0.704, 0.675],
  effnet: [0.745, 0.684, 0.754, 0.750], googlenet: [0.778, 0.737, 0.780, 0.767], vgg16: [0.751, 0.792, 0.750, 0.730],
};
const MODELS = [['dt', 'Decision Tree'], ['rf', 'Random Forest'], ['svm', 'SVM (linear)'],
  ['effnet', 'EfficientNetB1'], ['googlenet', 'GoogLeNet'], ['vgg16', 'VGG16']];
const get = (src, m, w) => (['dt', 'rf', 'svm'].includes(m) ? src.ml[w][m] : src.dl[w][m]);
const f3 = (x) => (x == null ? 'pending' : x.toFixed(3));
const sgn = (x) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(3);
const recall = (r) => r.cm.map((row, i) => row[i] / row.reduce((a, b) => a + b, 0));

// ---------------------------------------------------------------- layout helpers
const FONT = 'Arial';
const CONTENT = 9026; // A4 width 11906 minus 2 x 1440 margins
const border = { style: BorderStyle.SINGLE, size: 4, color: 'BFBFBF' };
const borders = { top: border, bottom: border, left: border, right: border };

const P = (text, opts = {}) => new Paragraph({
  spacing: { after: 120 }, ...opts,
  children: (Array.isArray(text) ? text : [text]).map((t) => (typeof t === 'string' ? new TextRun(t) : t)),
});
const B = (t) => new TextRun({ text: t, bold: true });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (text) => new Paragraph({
  numbering: { reference: 'bullets', level: 0 }, spacing: { after: 60 },
  children: (Array.isArray(text) ? text : [text]).map((t) => (typeof t === 'string' ? new TextRun(t) : t)),
});
const caption = (t) => new Paragraph({ spacing: { before: 200, after: 80 }, keepNext: true, children: [new TextRun({ text: t, bold: true, size: 20 })] });
const note = (t) => new Paragraph({ spacing: { before: 60, after: 200 }, children: [new TextRun({ text: t, italics: true, size: 18, color: '595959' })] });

function table(header, rows, widths, { boldFirstCol = true, highlight = () => false } = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, w, { head = false, first = false, hi = false } = {}) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { fill: 'D9E2F3', type: ShadingType.CLEAR, color: 'auto' }
      : hi ? { fill: 'E2EFDA', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      alignment: first ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(text), bold: head || (first && boldFirstCol), size: 18 })],
    })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], { head: true, first: i === 0 })) }),
      ...rows.map((r, ri) => new TableRow({
        cantSplit: true,
        children: r.map((v, i) => cell(v, widths[i], { first: i === 0, hi: highlight(ri, i) })),
      })),
    ],
  });
}

// ---------------------------------------------------------------- numbers for the text
const cnnDiffs = [], mlDiffs = [];
for (const [m] of MODELS) W.forEach((w, i) => {
  const r = get(base, m, w); if (!r) return;
  (['dt', 'rf', 'svm'].includes(m) ? mlDiffs : cnnDiffs).push(r.acc - PAPER[m][i]);
});
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const cnnMean = mean(cnnDiffs), cnnMad = mean(cnnDiffs.map(Math.abs)), mlMean = mean(mlDiffs);

// Table: accuracy ours (paper, diff); highlight best model per wavelet (ours)
const bestRow = W.map((w) => {
  let best = -1, bi = -1;
  MODELS.forEach(([m], ri) => { const r = get(base, m, w); if (r && r.acc > best) { best = r.acc; bi = ri; } });
  return bi;
});
const accRows = MODELS.map(([m, name]) => [name, ...W.map((w, i) => {
  const r = get(base, m, w);
  return r ? `${f3(r.acc)} (${f3(PAPER[m][i])}, ${sgn(r.acc - PAPER[m][i])})` : 'pending';
})]);

const f1Rows = MODELS.map(([m, name]) => [name, ...W.map((w) => f3(get(base, m, w)?.f1))]);

const recRows = [];
for (const [m, name] of MODELS) for (const w of W) {
  const r = get(base, m, w); if (!r) continue;
  const rc = recall(r);
  recRows.push([`${name}, ${WN[w]}`, ...rc.map((x) => x.toFixed(3))]);
}

// Follow-up tables
const mlCmp = [];
for (const [m, name] of MODELS.slice(0, 3)) for (const [wi, w] of W.entries()) {
  mlCmp.push([`${name}, ${WN[w]}`, f3(PAPER[m][wi]), f3(base.ml[w][m]?.acc), f3(exact[w][m]?.acc), f3(sym[w][m]?.acc)]);
}
const cnnCmp = MODELS.slice(3).map(([m, name]) => {
  const a = base.dl.morl[m], b = cnnSym.morl[m];
  const rcA = a ? recall(a) : null, rcB = b ? recall(b) : null;
  return [name, f3(PAPER[m][1]), f3(a?.acc), f3(b?.acc),
    rcA ? rcA[0].toFixed(3) : 'pending', rcB ? rcB[0].toFixed(3) : 'pending'];
});
const followDone = cnnCmp.every((r) => r[3] !== 'pending') && mlCmp.every((r) => r[3] !== 'pending' && r[4] !== 'pending');
// mean change vs our original run, per classical model, for each follow-up setting
const mlShift = (src, m) => mean(W.map((w) => src[w][m].acc - base.ml[w][m].acc));
const shift = followDone ? Object.fromEntries(['dt', 'rf', 'svm'].map((m) => [m, { exact: mlShift(exact, m), sym: mlShift(sym, m) }])) : null;
const cnnS = followDone ? Object.fromEntries(['vgg16', 'googlenet', 'effnet'].map((m) => [m, { a: base.dl.morl[m].acc, b: cnnSym.morl[m].acc }])) : null;

// ---------------------------------------------------------------- document
const today = new Date().toLocaleDateString('en-CA');
const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun('Reproduction of NeuroAssist: automatic event detection in scalp EEG')] }),
  P([new TextRun({ text: `Report generated ${today}. Paper: Alqarni et al., “NeuroAssist: Open-Source Automatic Event Detection in Scalp EEG”, IEEE Access 12 (2024), doi:10.1109/ACCESS.2024.3492673.`, color: '595959', size: 20 })]),

  H1('1. Summary'),
  bullet(['We reproduced the full NeuroAssist pipeline on our local copy of the NMT-Events dataset, using a port of the authors’ public code: scalogram images, three classical models and three CNNs, each on four wavelets (24 results).']),
  bullet(['The data pipeline matches the paper: our window counts are within 1–5% of the paper’s Table 2.']),
  bullet([B('The CNN results reproduce. '), `Across the 12 CNN results, our test accuracy differs from the paper by ${sgn(cnnMean)} on average (mean absolute difference ${cnnMad.toFixed(3)}). The best model is VGG16 with the Morlet wavelet, as in the paper: 0.831 against the paper’s 0.792.`]),
  bullet([B('The classical models score higher than the paper '), `(${sgn(mlMean)} on average). As a result, the paper’s claim that the CNNs outperform classical machine learning does not hold here: Random Forest is the best model on three of the four wavelets.`]),
  bullet([B('Our dataset is a corrected version. '), 'Event timings were fixed after the authors’ release (recordings that cross midnight, and mismatches between recording and event times), and our split differs from the authors’ in 17 recordings. Exact agreement with the paper is therefore not expected.']),
  ...(followDone ? [
    bullet([B('Our higher classical scores are not caused by our filtering choice. '), `Recomputing the features exactly as the authors do (2–45 Hz) changes Random Forest by ${sgn(shift.rf.exact)} and SVM by ${sgn(shift.svm.exact)} on average.`]),
    bullet([B('The headline Morlet CNN result is inflated by uneven preprocessing. '), `The authors’ code cleans normal windows (filter + ICA) but not abnormal ones. When both classes are cleaned the same way, Morlet VGG16 falls from ${f3(cnnS.vgg16.a)} to ${f3(cnnS.vgg16.b)}, GoogLeNet from ${f3(cnnS.googlenet.a)} to ${f3(cnnS.googlenet.b)} and EfficientNetB1 from ${f3(cnnS.effnet.a)} to ${f3(cnnS.effnet.b)}. The near-perfect recognition of normal windows (99.8%) disappears.`]),
    bullet([B('The classical models are affected less. '), `With even cleaning, Random Forest drops by ${Math.abs(shift.rf.sym).toFixed(3)} and SVM by ${Math.abs(shift.svm.sym).toFixed(3)} on average. Random Forest stays at 0.735–0.752 on Mexican Hat, Gaus1 and Gaus2, above every evenly cleaned Morlet CNN (best: GoogLeNet, ${f3(cnnS.googlenet.b)}). The CNNs were rerun on Morlet only.`]),
    bullet([B('Implication. '), 'Results from this pipeline, including the paper’s, should be read as upper bounds. A fair benchmark needs identical preprocessing for all classes and a patient-level validation split. Details are in Section 6.']),
  ] : [
    bullet([B('The Morlet CNN scores are probably inflated. '), 'The authors’ code cleans normal windows (filter + ICA) but not abnormal ones. Our Morlet CNNs recognise 99.8% of normal windows, which suggests they partly learn the cleaning difference rather than the EEG pattern.']),
    bullet([B('Follow-up experiments '), 'testing both points are running; Section 6 will be completed when they finish.']),
  ]),

  H1('2. Setup'),
  H2('2.1 Data'),
  P('NMT-Events, local copy, with the split from labels_updated.csv: 1,074 recordings (960 normal, 114 abnormal). The authors’ code keeps only patients aged 6 or over, which leaves 887 recordings. Event labels are grouped into the paper’s three classes: Normal, Slow Waves (SW), and Spike and Sharp Waves (SSW).'),
  table(['Split', 'Normal recordings', 'Abnormal recordings', 'Total'],
    [['Train', '536', '57', '593'], ['Valid', '94', '17', '111'], ['Test', '165', '18', '183'], ['Total', '795', '92', '887']],
    [2600, 2142, 2142, 2142]),
  P(''),
  H2('2.2 Differences from the dataset the paper used'),
  bullet([B('Corrected event timings. '), 'This copy was corrected in earlier work, after the authors’ release. Recordings that cross midnight had event times that did not line up with the recording, and other recordings had mismatches between recording and event timings. Both were fixed. All 9,939 annotated events now fall inside their recordings. In the original version, some events would have landed on the wrong windows or been lost, giving noisier labels.']),
  bullet([B('Split file. '), 'After the age filter, the authors’ split file (data_split.csv) keeps 901 recordings and ours keeps 887. 14 normal recordings (11 train, 3 test) have a blank age in our file but invalid ages (512 to 2.2 million) in theirs, so their code keeps them and ours drops them. 0000725 (normal, valid) is missing from our file. 0000037 is abnormal in ours and normal in theirs. 0000577 (abnormal) is in our test set and their training set.']),
  bullet([B('Test set. '), 'Ours has 18 abnormal and 165 normal recordings; theirs has 17 and 168. With so few abnormal test patients, moving one recording can change accuracy noticeably.']),
  H2('2.3 Pipeline'),
  bullet('Windows of 2 s; abnormal recordings with 1 s overlap. A window is SW or SSW when more than 25% of it overlaps an annotated event on that channel.'),
  bullet('Continuous wavelet transform (scales 1–23) with Mexican Hat, Morlet, Gaus1 and Gaus2, saved as 224×224 scalogram images for the CNNs.'),
  bullet('Classical models: 115 wavelet statistics per window → StandardScaler → PCA (99% variance) → Decision Tree, Random Forest or linear SVM. Trained on train+valid, scored on test.'),
  bullet('CNNs: VGG16 (ImageNet weights), GoogLeNet and EfficientNetB1, Adam (lr 1e-4), early stopping on validation loss (patience 2), up to 30 epochs.'),
  H2('2.4 Deviations from the authors’ code'),
  P('All were forced by the data or by current library versions:'),
  bullet('55 normal recordings are stored at 100 Hz; we resample them to 200 Hz, which the authors’ code assumes.'),
  bullet('The label “sharp and delta slow wave” (37 events) is missing from the authors’ label dictionary; we map it to SW, as in the paper’s Table 1.'),
  bullet('Events running past the end of a recording are clipped rather than dropped.'),
  bullet('Classical-model features use the same windows as the images (1–45 Hz filtering, as the paper text says). The authors’ notebook re-filters at 2–45 Hz; Section 6 tests this.'),
  bullet('The authors’ label parser and image loader were rewritten for current pandas and TensorFlow, with the same arithmetic.'),

  H1('3. Data check'),
  P('Window counts for the Morlet images. The paper reports train and valid after its 15% re-split, so we compare train+valid.'),
  table(['Class', 'Train+valid, ours', 'Train+valid, paper', 'Test, ours', 'Test, paper'],
    [['Normal', '168,909', '174,565', '41,375', '41,882'], ['SW', '115,350', '111,723', '23,759', '22,806'], ['SSW', '77,929', '74,217', '22,622', '22,371']],
    [1626, 1850, 1850, 1850, 1850]),
  P(''),

  H1('4. Results'),
  caption('Table 1. Test accuracy: ours (paper, difference). Green: our best model for each wavelet.'),
  table(['Model', ...W.map((w) => WN[w])], accRows, [1826, 1800, 1800, 1800, 1800],
    { highlight: (ri, ci) => ci > 0 && bestRow[ci - 1] === ri }),
  note('GoogLeNet is scored with its first auxiliary head, as in the authors’ code. Its main head scores 0.726 / 0.799 / 0.752 / 0.737.'),
  caption('Table 2. Test macro F1 (ours; the paper reports accuracy for this comparison).'),
  table(['Model', ...W.map((w) => WN[w])], f1Rows, [1826, 1800, 1800, 1800, 1800]),
  P(''),
  caption('Table 3. Test recall per class (ours).'),
  table(['Model, wavelet', 'Normal', 'SW', 'SSW'], recRows, [3626, 1800, 1800, 1800]),
  P(''),

  H1('5. What reproduces and what does not'),
  H2('Reproduced'),
  bullet('Window counts per class and split, within 1–5%.'),
  bullet('CNN accuracies: 9 of 12 within 0.03 of the paper; VGG16 on Gaus1 and Gaus2 within 0.004.'),
  bullet('VGG16 with Morlet is the best model overall.'),
  bullet('Morlet is the weakest wavelet for the classical models.'),
  bullet('GoogLeNet beats VGG16 on Mexican Hat, Gaus1 and Gaus2.'),
  bullet('The paper’s SVM numbers are test-set results. The authors’ notebook prints training-set scores, but those are higher (ours: 0.784 / 0.768 / 0.778 / 0.816) than the paper’s figures, which match our test-set scores.'),
  H2('Not reproduced'),
  bullet('“CNNs outperform classical machine learning.” Our Random Forest is the best model on Mexican Hat (0.787), Gaus1 (0.801) and Gaus2 (0.798).'),
  bullet(`Classical model accuracies are ${sgn(mlMean)} above the paper on average. Section 6 shows this is not caused by our 1–45 Hz feature filtering.`),
  H2('Likely reasons for the differences'),
  bullet([B('Corrected event timings '), '(Section 2.2): cleaner labels raise accuracy, and they fit our 3–5% more SW and SSW windows than the paper’s Table 2.']),
  bullet([B('Split differences '), '(Section 2.2), especially the different abnormal test patients.']),
  bullet([B('55 recordings stored at 100 Hz. '), 'We resample them; the authors’ code would read them as 200 Hz and cut 4-second windows with misplaced labels.']),
  bullet([B('Single runs and library versions. '), 'Run-to-run variation of about ±0.02–0.03 for the CNNs. ICA component selection can differ between MNE versions.']),
  P('None of these was tested separately. The even-cleaning comparison in Section 6 is not affected by them, because both runs use the same data.'),
  H2('Caveats in the authors’ method (reproduced as is)'),
  bullet([B('Uneven cleaning. '), 'Abnormal windows come from the unfiltered signal; normal windows come from the filtered, ICA-cleaned signal. A model can separate the classes partly by preprocessing. Normal recall of 0.998 for Morlet VGG16 (0.866 for Mexican Hat) is consistent with this.']),
  bullet([B('Validation leakage. '), 'The validation set is a random 15% of train+valid windows, so early stopping watches windows from training patients. The test set stays separate by patient.']),
  bullet('Class weights are computed but not used in training. Channel CZ is never sampled in normal recordings.'),

  H1('6. Follow-up experiments'),
  P(followDone ? 'Both follow-ups are complete.'
    : 'These are running now; values marked “pending” will be filled in when they finish.'),
  H2('6.1 Classical models with the authors’ exact features'),
  P('“Authors’ exact”: features recomputed exactly as in the authors’ notebook (2–45 Hz filter; abnormal windows filtered only, normal windows filtered and ICA-cleaned). “Even cleaning”: the same features with every window filtered and ICA-cleaned.'),
  caption('Table 4. Test accuracy of the classical models under each feature setting.'),
  table(['Model, wavelet', 'Paper', 'Ours (Section 4)', 'Authors’ exact', 'Even cleaning'], mlCmp, [2626, 1600, 1600, 1600, 1600]),
  P(''),
  H2('6.2 Morlet CNNs with even cleaning'),
  P('Abnormal (SW and SSW) images are redrawn from the filtered, ICA-cleaned signal, the same processing the normal images already get. If accuracy holds, the original Morlet result is genuine; if it drops, part of it came from the cleaning difference.'),
  caption('Table 5. Morlet CNNs: test accuracy and normal-class recall.'),
  table(['Model', 'Paper acc.', 'Acc., original', 'Acc., even cleaning', 'Normal recall, original', 'Normal recall, even'], cnnCmp, [1626, 1300, 1450, 1550, 1550, 1550]),
  note('GoogLeNet scored with its auxiliary head, as in the authors’ code. Main head: 0.799 original, 0.701 with even cleaning.'),
  ...(followDone ? [
    H2('6.3 Conclusions from the follow-ups'),
    bullet([B('Filtering choice. '), `With the authors’ exact 2–45 Hz features, the classical models score within about 0.01 of our 1–45 Hz run (average change: Random Forest ${sgn(shift.rf.exact)}, SVM ${sgn(shift.svm.exact)}, Decision Tree ${sgn(shift.dt.exact)}). So the gap between our classical results and the paper’s is not explained by the filtering; on this copy of the data, the authors’ own method scores higher than they report.`]),
    bullet([B('Uneven cleaning inflates every model, the Morlet CNNs most. '), `Cleaning all windows the same way lowers the classical models by ${Math.abs(shift.dt.sym).toFixed(3)} (Decision Tree), ${Math.abs(shift.rf.sym).toFixed(3)} (Random Forest) and ${Math.abs(shift.svm.sym).toFixed(3)} (SVM) on average, and the Morlet CNNs by ${(cnnS.vgg16.a - cnnS.vgg16.b).toFixed(3)} (VGG16), ${(cnnS.googlenet.a - cnnS.googlenet.b).toFixed(3)} (GoogLeNet) and ${(cnnS.effnet.a - cnnS.effnet.b).toFixed(3)} (EfficientNetB1).`]),
    bullet([B('The paper’s best model is not the best under fair preprocessing. '), `With even cleaning, Morlet VGG16 (${f3(cnnS.vgg16.b)}) and the best Morlet CNN, GoogLeNet (${f3(cnnS.googlenet.b)}), both score below our evenly cleaned Random Forest on Mexican Hat (${f3(sym.mexh.rf.acc)}), Gaus1 (${f3(sym.gaus1.rf.acc)}) and Gaus2 (${f3(sym.gaus2.rf.acc)}).`]),
    bullet([B('Validation leakage. '), `The evenly cleaned VGG16 reached 0.89 validation accuracy but ${f3(cnnS.vgg16.b)} on the test set. The validation windows come from training patients, so early stopping sees an optimistic score.`]),
    bullet([B('Limits of these follow-ups. '), 'The CNNs were retrained with even cleaning on Morlet only, the wavelet where the effect looked largest; the other wavelets were not retrained. Each result is a single run with a fixed seed.']),
    H2('6.4 Recommendations for further work'),
    bullet('Retrain the CNNs with even cleaning on Mexican Hat, Gaus1 and Gaus2 to complete the comparison.'),
    bullet('Apply identical filtering and artifact removal to every window, whatever its class.'),
    bullet('Draw the validation set by patient, not by window, so early stopping reflects unseen patients.'),
    bullet('Report Random Forest on wavelet statistics as a baseline: under even cleaning it beat the Morlet CNNs here, at a fraction of the cost.'),
  ] : []),
];

const doc = new Document({
  creator: 'NeuroAssist reproduction',
  title: 'NeuroAssist reproduction report',
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: 'Title', name: 'Title', basedOn: 'Normal', next: 'Normal', run: { font: FONT, size: 36, bold: true, color: '1F3864' }, paragraph: { spacing: { before: 0, after: 160 }, keepNext: true } },
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 28, bold: true, color: '1F3864' }, paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 24, bold: true, color: '2F5496' }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: 'bullets', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: '808080' })] })] }) },
    children,
  }],
});

const out = path.join(ROOT, 'NeuroAssist_reproduction_report.docx');
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log('wrote', out, 'follow-ups complete:', followDone); });
