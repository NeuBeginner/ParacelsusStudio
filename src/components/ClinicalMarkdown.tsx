import React from 'react';

interface ClinicalMarkdownProps {
  content: string;
}

function renderInline(text: string): React.ReactNode[] {
  const tokens: React.ReactNode[] = [];
  const regex = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      tokens.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith('**') && token.endsWith('**')) {
      tokens.push(
        <strong key={key++} className="font-semibold text-[var(--text-primary)]">
          {token.slice(2, -2)}
        </strong>,
      );
    } else if (token.startsWith('*') && token.endsWith('*')) {
      tokens.push(
        <em key={key++} className="italic text-[var(--text-secondary)]">
          {token.slice(1, -1)}
        </em>,
      );
    } else if (token.startsWith('`') && token.endsWith('`')) {
      tokens.push(
        <code
          key={key++}
          className="font-mono text-[12.5px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--text-primary)]"
        >
          {token.slice(1, -1)}
        </code>,
      );
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    tokens.push(text.slice(lastIndex));
  }
  return tokens;
}

export function ClinicalMarkdown({ content }: ClinicalMarkdownProps) {
  const lines = content.split('\n');
  const blocks: React.ReactNode[] = [];
  let i = 0;
  let blockKey = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    if (/^[-*_]{3,}$/.test(trimmed)) {
      blocks.push(<hr key={blockKey++} className="my-4 border-[var(--border-soft)]" />);
      i++;
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = headingMatch[2];
      if (level <= 2) {
        blocks.push(
          <h3
            key={blockKey++}
            className="text-[16px] font-semibold text-[var(--text-primary)] mt-4 mb-2 first:mt-0"
          >
            {renderInline(text)}
          </h3>,
        );
      } else if (level === 3) {
        blocks.push(
          <h4
            key={blockKey++}
            className="text-[15px] font-semibold text-[var(--text-primary)] mt-3.5 mb-1.5 first:mt-0"
          >
            {renderInline(text)}
          </h4>,
        );
      } else {
        blocks.push(
          <h5
            key={blockKey++}
            className="text-[14px] font-semibold text-[var(--accent)] mt-3 mb-1 first:mt-0"
          >
            {renderInline(text)}
          </h5>,
        );
      }
      i++;
      continue;
    }

    if (trimmed.includes('|') && i + 1 < lines.length && /^[\s|:-]+$/.test(lines[i + 1].trim())) {
      const parseRow = (row: string) =>
        row
          .trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((c) => c.trim());

      const headers = parseRow(trimmed);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes('|')) {
        rows.push(parseRow(lines[i]));
        i++;
      }

      blocks.push(
        <div
          key={blockKey++}
          className="my-3 overflow-x-auto rounded-lg border border-[var(--border-subtle)]"
        >
          <table className="w-full text-left border-collapse text-[13px]">
            <thead>
              <tr className="bg-[var(--bg-muted-panel)] border-b border-[var(--border-subtle)]">
                {headers.map((h, idx) => (
                  <th
                    key={idx}
                    className="px-3 py-2 font-semibold text-[var(--text-primary)] whitespace-nowrap"
                  >
                    {renderInline(h)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-soft)]">
              {rows.map((r, rIdx) => (
                <tr key={rIdx} className="bg-[var(--bg-surface)]">
                  {r.map((cell, cIdx) => (
                    <td
                      key={cIdx}
                      className="px-3 py-2 text-[var(--text-body)] tabular-nums align-top"
                    >
                      {renderInline(cell)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    if (/^[-*•]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ''));
        i++;
      }
      blocks.push(
        <ul key={blockKey++} className="my-2 space-y-1.5 pl-5 list-disc marker:text-[var(--accent)]">
          {items.map((item, idx) => (
            <li key={idx} className="text-[14.5px] leading-[1.6] text-[var(--text-body)]">
              {renderInline(item)}
            </li>
          ))}
        </ul>,
      );
      continue;
    }

    if (/^\d+[.)]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+[.)]\s+/, ''));
        i++;
      }
      blocks.push(
        <ol
          key={blockKey++}
          className="my-2 space-y-1.5 pl-5 list-decimal marker:text-[var(--accent)] marker:font-medium"
        >
          {items.map((item, idx) => (
            <li key={idx} className="text-[14.5px] leading-[1.6] text-[var(--text-body)]">
              {renderInline(item)}
            </li>
          ))}
        </ol>,
      );
      continue;
    }

    const paraLines: string[] = [trimmed];
    i++;
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^(#{1,4}\s+|[-*•]\s+|\d+[.)]\s+|[-*_]{3,}$)/.test(lines[i].trim())
    ) {
      paraLines.push(lines[i].trim());
      i++;
    }
    blocks.push(
      <p
        key={blockKey++}
        className="my-2 text-[14.5px] leading-[1.65] text-[var(--text-body)] first:mt-0 last:mb-0"
      >
        {renderInline(paraLines.join(' '))}
      </p>,
    );
  }

  return <div className="clinical-prose">{blocks}</div>;
}
