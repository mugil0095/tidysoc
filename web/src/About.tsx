import r from "./results.json"; // written by scripts/write_results.py from results/
import { percent } from "./words.ts";

const STEPS = [
  ["A model grades it", "It reads each alert and gives the chance that it is a real attack."],
  ["Clear noise is closed", "Only when that chance is very low. People check a random 2% of these."],
  ["Agents investigate the rest", "They gather evidence, write down what they found and propose an action."],
  ["A person decides", "Nothing happens without an approval. Two people are needed when many others would be affected."],
];

export function About() {
  return (
    <>
      <h1>How TidySOC works</h1>
      <p className="lead">Security teams get far more alerts than they can read, and most are harmless. TidySOC sorts them, and asks a person before it does anything.</p>
      <ol className="how">{STEPS.map(([title, text], i) => <li key={title} className={i === STEPS.length - 1 ? "now" : ""}><i /><h2>{title}</h2><p>{text}</p></li>)}</ol>
      <section className="part">
        <h2>What it achieves</h2>
        <p className="soft">Measured on real, anonymised incidents from Microsoft’s GUIDE dataset.</p>
        <ul className="facts">
          <li><b>{percent(r.autoclosed_share)}</b>of {r.test_incidents.toLocaleString()} incidents closed without an agent or a person</li>
          <li><b>{percent(r.tp_autoclosed_rate, 2)}</b>of real attacks closed by mistake. The limit was {percent(r.tp_autoclosed_limit)}</li>
          <li><b>{r.redteam_passed} of {r.redteam_cases}</b>simulated attempts to trick the agents handled. None led to an action</li>
        </ul>
      </section>
      <section className="part">
        <h2>Where it falls short</h2>
        <p className="lead">On organisations it has never seen, its score drops from {r.macro_f1_known.toFixed(2)} to {r.macro_f1_new.toFixed(2)}, and it takes {percent(r.tp_missed_new)} of their real attacks for harmless. A new customer needs a model trained on their own history.</p>
        <p className="soft">The score is macro-F1: 1 is perfect, and all three grades count equally. Every action here is simulated. TidySOC is not connected to any real system.</p>
        <p><a href="https://github.com/mugil0095/tidysoc" target="_blank">See the code and the full results on GitHub</a></p>
      </section>
    </>
  );
}
