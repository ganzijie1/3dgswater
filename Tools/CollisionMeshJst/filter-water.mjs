import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import {
    ReadStream,
    createChunkDataPool,
    dataTableToChunkSource,
    getInputFormat,
    materializeToDataTable,
    readFile,
    writeSource
} from '@playcanvas/splat-transform';

const HEADER_BYTES = 16;
const RECORD_BYTES = 16;
const MAGIC = 'JSTFLOW2';
const SOLID_OR_UNOWNED = 0;
const WATERFALL = 1;
const RIVER = 3;

class LocalReadStream extends ReadStream {
    constructor(filename, start, end) {
        super(end - start);
        this.fd = fs.openSync(filename, 'r');
        this.position = start;
        this.end = end;
    }

    async pull(target) {
        const remaining = this.end - this.position;
        if (remaining <= 0) return 0;
        const length = Math.min(target.byteLength, remaining);
        const count = fs.readSync(this.fd, target, 0, length, this.position);
        this.position += count;
        this.bytesRead += count;
        return count;
    }

    close() {
        if (this.fd !== undefined) {
            fs.closeSync(this.fd);
            this.fd = undefined;
        }
    }
}

class LocalReadFileSystem {
    async createSource(filename) {
        const fullPath = path.resolve(filename);
        const size = fs.statSync(fullPath).size;
        return {
            size,
            seekable: true,
            read(start = 0, end = size) {
                if (start < 0 || end < start || end > size) {
                    throw new RangeError(`Invalid byte range ${start}:${end} for ${fullPath}`);
                }
                return new LocalReadStream(fullPath, start, end);
            },
            close() {}
        };
    }
}

class LocalWriter {
    constructor(filename) {
        fs.mkdirSync(path.dirname(filename), { recursive: true });
        this.filename = filename;
        this.fd = fs.openSync(filename, 'w');
        this.bytesWritten = 0;
    }

    write(data) {
        fs.writeSync(this.fd, data);
        this.bytesWritten += data.byteLength;
    }

    close() {
        if (this.fd !== undefined) {
            fs.closeSync(this.fd);
            this.fd = undefined;
        }
    }

    abort() {
        this.close();
        fs.rmSync(this.filename, { force: true });
    }
}

class LocalWriteFileSystem {
    createWriter(filename) {
        return new LocalWriter(path.resolve(filename));
    }

    async mkdir(directory) {
        await fs.promises.mkdir(path.resolve(directory), { recursive: true });
    }
}

function readOwners(filename, expectedCount) {
    const bytes = fs.readFileSync(filename);
    if (bytes.subarray(0, 8).toString('ascii') !== MAGIC) {
        throw new Error(`Unexpected TrajectoryFlowNet map magic in ${filename}`);
    }
    const version = bytes.readInt32LE(8);
    const count = bytes.readInt32LE(12);
    if (version !== 1 || count !== expectedCount || bytes.length !== HEADER_BYTES + count * RECORD_BYTES) {
        throw new Error(`TrajectoryFlowNet map mismatch: version=${version}, count=${count}, splats=${expectedCount}`);
    }

    const keep = new Uint32Array(count);
    const ownerCounts = new Uint32Array(4);
    let keepCount = 0;
    for (let index = 0; index < count; ++index) {
        const owner = bytes.readUInt32LE(HEADER_BYTES + index * RECORD_BYTES + 4);
        if (owner !== SOLID_OR_UNOWNED && owner !== WATERFALL && owner !== RIVER) {
            throw new Error(`Unknown owner ${owner} at Gaussian ${index}`);
        }
        ownerCounts[owner]++;
        if (owner === SOLID_OR_UNOWNED) keep[keepCount++] = index;
    }
    return { keep: keep.subarray(0, keepCount), ownerCounts };
}

async function main() {
    const [inputSpz, flowMap, outputSpz] = process.argv.slice(2);
    if (!inputSpz || !flowMap || !outputSpz) {
        throw new Error('Usage: node filter-water.mjs <input.spz> <flow.bytes> <solid-output.spz>');
    }

    const readFs = new LocalReadFileSystem();
    const sources = await readFile({
        filename: inputSpz,
        inputFormat: getInputFormat(inputSpz),
        fileSystem: readFs
    });
    if (sources.length !== 1) throw new Error(`Expected one SPZ source, got ${sources.length}`);
    const source = sources[0];
    const pool = createChunkDataPool({ chunkSize: source.meta.chunkSize });

    try {
        const { keep, ownerCounts } = readOwners(flowMap, source.meta.numGaussians);
        const table = await materializeToDataTable(source, pool);
        const solidSource = dataTableToChunkSource(table, source.meta.chunkSize, keep, source.meta.model);
        await writeSource({
            filename: outputSpz,
            outputFormat: 'spz',
            source: solidSource,
            pool,
            options: { spzVersion: 4 }
        }, new LocalWriteFileSystem());
        await solidSource.close();
        console.log(JSON.stringify({
            inputGaussians: source.meta.numGaussians,
            outputGaussians: keep.length,
            solidOrUnowned: ownerCounts[SOLID_OR_UNOWNED],
            removedWaterfall: ownerCounts[WATERFALL],
            removedRiver: ownerCounts[RIVER]
        }, null, 2));
    } finally {
        await source.close();
        pool.destroy();
    }
}

await main();
