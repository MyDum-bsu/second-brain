// Exact input formats used for the original lecture embeddings.
export function lectureText({ course, lecturer, topic, path, duration }, markdown) {
  return [
    `ШАД Яндекса | Курс: ${course} | Лектор: ${lecturer} | Тема: ${topic}`,
    `Видео: ${path} (${duration})`,
    markdown,
  ].join("\n");
}

export function sectionText({ course, lecturer, topic, path, tags }, title, block) {
  return [
    title,
    `Курс: ${course} | Лекция: ${topic} | Лектор: ${lecturer}`,
    `Видео: ${path} [${block.mmss_range}]`,
    block.verbatim_quote,
    block.concrete_mechanism,
    block.why_it_matters,
    `Теги: ${[...new Set([...block.interview_tags, ...tags])].join(", ")}`,
  ].filter(Boolean).join("\n");
}
