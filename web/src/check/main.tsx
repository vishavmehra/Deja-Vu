import { Fragment, StrictMode, useEffect, useRef, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import { USE_MOCK } from "../shared/env";
import "../shared/base.css";
import "./check.css";
import { REPLY_ACK } from "./fallbackReply.generated";
import { MAX_TEXT_CHARS, postCheck, type Lang } from "./postCheck";

const COUNT_FROM = MAX_TEXT_CHARS * 0.9; // the counter appears from here

// Static form notices, owner-approved English. Not advice and not replies, so not in core/replies.py.
const NOTICE_NOT_GENUINE_EN = "This service cannot confirm that any message is genuine.";
const NOTICE_NOT_GENUINE_HI = "यह सेवा किसी भी संदेश के असली होने की पुष्टि नहीं कर सकती।"; // Hindi approved by the owner, 2026-12-26
const NOTICE_NO_PERSONAL_EN = "Do not paste real names, account numbers or other personal details.";
const NOTICE_NO_PERSONAL_HI = "असली नाम, खाता संख्या या अन्य निजी जानकारी यहाँ न चिपकाएँ।"; // Hindi approved by the owner, 2026-12-26

type State = { kind: "idle" } | { kind: "sending"; ack: string } | { kind: "done"; reply: string };

function browserLang(): Lang {
  const tag = navigator.language.toLowerCase();
  if (!tag.startsWith("hi")) return "en";
  return tag.startsWith("hi-latn") ? "hi-Latn" : "hi";
}

/**
 * Every character of the API's text, unchanged; only the first line is emphasised. Each line
 * is marked with its own language: a Hinglish reply is Hindi lines and then an English one.
 */
function Reply({ text }: { text: string }) {
  return (
    <p className="reply">
      {text.split("\n").map((line, i) => {
        const lang = /[\u0900-\u097F]/.test(line) ? "hi" : "en";
        const Line = i ? "span" : "strong";
        return (
          <Fragment key={i}>
            {i > 0 && "\n"}
            <Line lang={lang}>{line}</Line>
          </Fragment>
        );
      })}
    </p>
  );
}

function Check() {
  const [text, setText] = useState("");
  const [picked, setLang] = useState<Lang | null>(null);
  const [moneyMoved, setMoneyMoved] = useState(false);
  const [state, setState] = useState<State>({ kind: "idle" });
  const message = useRef<HTMLTextAreaElement>(null);
  const restarted = useRef(false);
  // For the acknowledgement and the fallback only. The server picks the reply's language
  // from the forward unless the person has chosen one.
  const guess = picked ?? (/[\u0900-\u097F]/.test(text) ? "hi" : browserLang());

  // "Another message" removes its own button, so put focus back on the message box.
  useEffect(() => {
    if (state.kind === "idle" && restarted.current) message.current?.focus();
  }, [state.kind]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (state.kind === "sending") return;
    setState({ kind: "sending", ack: REPLY_ACK[guess] });
    const request = { text, lang: picked ?? undefined, money_moved: moneyMoved };
    setState({ kind: "done", reply: await postCheck(request, guess) });
  }

  function restart() {
    restarted.current = true;
    setText("");
    setMoneyMoved(false);
    setState({ kind: "idle" });
  }

  return (
    <>
      {USE_MOCK && (
        <p className="sample">SAMPLE DATA · <span lang="hi">नमूना</span>: nothing is sent or checked</p>
      )}
      <main>
        {/* Outside the live region and the form: shown before and after every result. */}
        <p className="note standing">
          {NOTICE_NOT_GENUINE_EN}
          <span lang="hi" className="block">{NOTICE_NOT_GENUINE_HI}</span>
        </p>
        {/* Present before the reply arrives, so a screen reader hears it arrive. */}
        <div aria-live="assertive">
          {/* Rendered exactly as it was received. */}
          {state.kind === "done" && <Reply text={state.reply} />}
          {/* docs/flow.md section 9: the fixed acknowledgement while the check runs. */}
          {state.kind === "sending" && <Reply text={state.ack} />}
        </div>
        {state.kind === "done" ? (
          <button type="button" className="primary" onClick={restart}>
            Another message / <span lang="hi">दूसरा संदेश</span>
          </button>
        ) : (
          <form onSubmit={submit}>
            <h1>
              <label htmlFor="msg">
                Paste the message here
                <span lang="hi">संदेश यहाँ चिपकाएँ</span>
              </label>
            </h1>
            <p id="privacy" className="note">
              {NOTICE_NO_PERSONAL_EN}
              <span lang="hi" className="block">{NOTICE_NO_PERSONAL_HI}</span>
            </p>
            <textarea id="msg" ref={message} rows={8} required maxLength={MAX_TEXT_CHARS} aria-describedby="privacy count"
              value={text} onChange={(e) => setText(e.target.value)} />
            {/* Spoken only once the box is full, so typing is not interrupted. */}
            <p id="count" className="count" aria-live={text.length >= MAX_TEXT_CHARS ? "polite" : "off"}>
              {text.length >= COUNT_FROM && `${text.length} / ${MAX_TEXT_CHARS}`}
            </p>
            <label className="row">
              <span>Reply language / <span lang="hi">उत्तर की भाषा</span></span>
              <select value={picked ?? ""} onChange={(e) => setLang((e.target.value || null) as Lang | null)}>
                <option value="">Automatic / अपने आप</option>
                <option value="en">English</option>
                <option value="hi" lang="hi">हिन्दी</option>
                <option value="hi-Latn">Hinglish</option>
              </select>
            </label>
            <label className="row tick">
              <input type="checkbox" checked={moneyMoved} onChange={(e) => setMoneyMoved(e.target.checked)} />
              <span>Money has already been sent<span lang="hi" className="block">पैसे भेजे जा चुके हैं</span></span>
            </label>
            {/* aria-disabled, not disabled: a disabled button drops keyboard focus. */}
            <button type="submit" className="primary" aria-disabled={state.kind === "sending"}>
              {state.kind === "sending"
                ? <>Sending… / <span lang="hi">भेज रहे हैं…</span></>
                : <>Check / <span lang="hi">जांचें</span></>}
            </button>
          </form>
        )}
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><Check /></StrictMode>);
