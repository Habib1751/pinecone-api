import { Pinecone } from "@pinecone-database/pinecone";
import OpenAI from "openai";


function normalize(text) {
  return text.replace(/\r\n/g, "\n").replace(/\t/g, " ").trim();
}

// split Google Doc into templates by your delimiter "....."
function splitTemplatesByDelimiter(fullText, delimiter = ".....") {
  return fullText
    .split(delimiter)
    .map(s => normalize(s))
    .filter(Boolean);
}

// count "hyper" occurrences in a case-insensitive way
function countHyper(text) {
  const m = text.match(/hyper/gi);
  return m ? m.length : 0;
}

// chunk text by paragraphs up to chunkSize characters
function paragraphChunk(text, chunkSize = 1000) {
  const paras = text
    .split(/\n{2,}/g)      // groups of blank lines
    .map(p => p.trim())
    .filter(Boolean);

  const chunks = [];
  let buffer = "";

  for (const p of paras) {
    if ((buffer + "\n\n" + p).length <= chunkSize) {
      buffer = buffer ? buffer + "\n\n" + p : p;
    } else {
      if (buffer) chunks.push(buffer);
      if (p.length <= chunkSize) {
        buffer = p;
      } else {
        // paragraph itself is long; hard-split by char
        const parts = p.match(new RegExp(`.{1,${chunkSize}}`, "g")) || [p];
        if (parts.length) {
          chunks.push(...parts.slice(0, parts.length - 1));
          buffer = parts[parts.length - 1];
        }
      }
    }
  }
  if (buffer) chunks.push(buffer);
  return chunks;
}

// simple Markdown “formatting” placeholder
function formatToMarkdown(text) {
  return `**Processed Content**\n\n${text}`;
}

/**
 * Batch upsert to Pinecone because Pinecone prefers 50-100 vectors/request
 */
async function upsertInBatches(index, vectors, namespace, batchSize = 100) {
  for (let i = 0; i < vectors.length; i += batchSize) {
    const batch = vectors.slice(i, i + batchSize);
    // Pinecone v3 SDK accepts { vectors, namespace }
    await index.upsert({ vectors: batch, namespace });
  }
}

export default async function handler(req, res) {
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Only POST allowed" });
  }

  try {
    const { text, templates } = req.body || {};
    if (!text && (!templates || !Array.isArray(templates))) {
      return res.status(400).json({
        error: "Provide either { text } or { templates: string[] }"
      });
    }

    // 1) Build the list of templates
    let templateList = [];
    if (Array.isArray(templates) && templates.length) {
      templateList = templates.map(t => normalize(t));
    } else {
      const formatted = formatToMarkdown(normalize(text));
      templateList = splitTemplatesByDelimiter(formatted, ".....");
    }

    if (!templateList.length) {
      return res.status(400).json({ error: "No templates found after splitting." });
    }

    // 2) Expand templates into chunks with metadata
    // id format: template_{tIdx}_chunk_{cIdx}
    const expandedChunks = [];
    templateList.forEach((tpl, tIdx) => {
      const hyperCount = countHyper(tpl);
      const chunks = paragraphChunk(tpl, 1000);
      chunks.forEach((chunk, cIdx) => {
        expandedChunks.push({
          id: `template_${tIdx}_chunk_${cIdx}`,
          text: chunk,
          templateIndex: tIdx,
          chunkIndex: cIdx,
          hyperCount
        });
      });
    });

    // 3) Generate embeddings (parallel with sane concurrency)
    const model = process.env.EMBEDDING_MODEL || "text-embedding-3-small";
    const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

    // To avoid hitting rate limits, you can chunk this loop if needed.
    const embedded = [];
    for (const item of expandedChunks) {
      const resp = await openai.embeddings.create({
        model,
        input: item.text
      });
      embedded.push({
        id: item.id,
        values: resp.data[0].embedding,
        metadata: {
          text: item.text,                  // beware of metadata size; store shortened text if huge
          template_index: item.templateIndex,
          chunk_index: item.chunkIndex,
          hyper_count: item.hyperCount,
          model
        }
      });
    }

    // 4) Upsert to Pinecone
    const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
    const index = pinecone.Index(process.env.PINECONE_INDEX);
    const namespace = process.env.PINECONE_NAMESPACE || undefined;

    // IMPORTANT: dimension of index must match selected embedding model.
    await upsertInBatches(index, embedded, namespace, 100);

    return res.status(200).json({
      message: "Embeddings stored successfully",
      templates_found: templateList.length,
      chunks_created: expandedChunks.length,
      model_used: model,
      namespace: namespace || null,
      index: process.env.PINECONE_INDEX
    });
  } catch (error) {
    console.error("INGEST ERROR:", error?.response?.data || error);
    return res.status(500).json({ error: "Internal server error" });
  }
}
