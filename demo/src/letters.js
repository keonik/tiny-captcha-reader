export function lettersRead(logits, alphabet) {
  const characters = Array.from(alphabet);
  const classes = characters.length + 1;
  const steps = logits.length / classes;
  const letters = [];
  let previous = 0;
  for (let step = 0; step < steps; step++) {
    const row = logits.subarray(step * classes, (step + 1) * classes);
    let best = 0;
    for (let k = 1; k < classes; k++) if (row[k] > row[best]) best = k;
    let sum = 0;
    for (let k = 0; k < classes; k++) sum += Math.exp(row[k] - row[best]);
    const sureness = 1 / sum;
    if (best !== 0) {
      const at = (step + 0.5) / steps;
      if (best !== previous) letters.push({ c: characters[best - 1], at, sureness });
      else if (sureness > letters.at(-1).sureness) Object.assign(letters.at(-1), { at, sureness });
    }
    previous = best;
  }
  return letters.map(({ c, at }) => ({ c, at }));
}

const DIGITS = ["a zero", "a one", "a two", "a three", "a four", "a five", "a six", "a seven"];
const NAMES = [...DIGITS, "an eight", "a nine"];
const name = (c) => NAMES["0123456789".indexOf(c)] ?? `the letter ${c}`;

function edits(read, truth) {
  const cost = Array.from({ length: read.length + 1 }, (_, i) =>
    Array.from({ length: truth.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)),
  );
  for (let i = 1; i <= read.length; i++) {
    for (let j = 1; j <= truth.length; j++) {
      cost[i][j] = Math.min(
        cost[i - 1][j - 1] + (read[i - 1] === truth[j - 1] ? 0 : 1),
        cost[i - 1][j] + 1,
        cost[i][j - 1] + 1,
      );
    }
  }
  const out = [];
  let i = read.length;
  let j = truth.length;
  while (i > 0 || j > 0) {
    const differs = i > 0 && j > 0 && read[i - 1] !== truth[j - 1];
    if (i > 0 && j > 0 && cost[i][j] === cost[i - 1][j - 1] + (differs ? 1 : 0)) {
      if (differs) out.unshift({ at: i - 1, got: read[i - 1], was: truth[j - 1] });
      i--;
      j--;
    } else if (i > 0 && cost[i][j] === cost[i - 1][j] + 1) {
      out.unshift({ at: i - 1, got: read[i - 1] });
      i--;
    } else {
      out.unshift({ was: truth[j - 1] });
      j--;
    }
  }
  return out;
}

function sentence({ got, was }) {
  if (got && was) return `Read ${name(got)}. It was ${name(was)}.`;
  if (got) return `Read ${name(got)}, which was not there.`;
  return `Missed ${name(was)}.`;
}

export function judge(read, truth) {
  const wrong = edits(read, truth);
  const off = Array.from(read, (_, i) => wrong.some((e) => e.at === i));
  if (!wrong.length) return { right: true, off, verdict: "✓ Read right" };
  const said = read ? wrong.map(sentence).join(" ") : `Read nothing. It was ${truth}.`;
  return { right: false, off, verdict: `✗ ${said}` };
}
