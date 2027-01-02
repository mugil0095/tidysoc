import r from "./results.json"; // written by scripts/write_results.py from results/
import { percent } from "./words.ts";

const STEPS = [
  ["A model grades it", "It reads each alert and gives the chance that it is a real attack."],
  ["Clear noise is closed", "Only when that chance is very low."],
  ["Agents investigate the rest", "They gather evidence, write down what they found and propose an action."],
  ["A person decides", `Nothing happens without an approval. Two people are needed when many others would be affected. One approval settles every case that waits for the same action on the same account, device or address. For ${r.approval.days} days it also counts for new ones that involve no other device or account, if the model is at least ${percent(r.approval.sure)} sure of an attack. For uploaded alerts only a person’s grade counts. One click undoes it in all of them. A person also looks at what seems harmless when the model still sees a real chance of an attack, or when the most similar earlier incident was one, even if that is only found out later. People check 2% of the cases that closed without them.`],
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
        <p className="lead">At an organisation it has never seen, its score is {r.new_customer[0].macro_f1.toFixed(2)} instead of {r.macro_f1_known.toFixed(2)}, and it takes {percent(r.new_customer[0].tp_missed_rate)} of the real attacks for harmless. After people there have graded 20 of their own alerts, the score is {r.new_customer[20].macro_f1.toFixed(2)} and it still misses {percent(r.new_customer[20].tp_missed_rate)}. The agents check every uploaded incident that people have not graded yet, but the model’s grade counts: in a test, only {r.rescued.k} of {r.rescued.n} attacks that model {r.rescued.model} missed reached a person that way.</p>
        <p className="soft">The score is macro-F1: 1 is perfect, and all three grades count equally. Every action here is simulated. TidySOC is not connected to any real system.</p>
        <p><a href="https://github.com/mugil0095/tidysoc" target="_blank">See the code and the full results on GitHub</a></p>
      </section>
    </>
  );
}
