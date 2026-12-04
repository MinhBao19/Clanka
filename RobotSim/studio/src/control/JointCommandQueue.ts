export type JointTargets = Record<string, number>;

export interface JointCommandQueueOptions {
    send: (targets: JointTargets) => Promise<unknown>;

    onAccepted: (targets: JointTargets) => void;

    onRejected: (
        targets: JointTargets,
        error: unknown,
    ) => void;

    onBusy: (busy: boolean) => void;

    frequency?: number;
}

export class JointCommandQueue {
    private pending: JointTargets = {};

    private timer: number | null = null;

    private active = false;

    private disposed = false;

    private immediate = false;

    private lastSent = -Infinity;

    private readonly interval: number;

    private readonly options: JointCommandQueueOptions;

    constructor(options: JointCommandQueueOptions) {
        this.options = options;

        const frequency = options.frequency ?? 20;

        if (!Number.isFinite(frequency) || frequency <= 0) {
            throw new Error("Invalid command frequency");
        }

        this.interval = 1000 / frequency;
    }

    get busy(): boolean {
        return this.active
            || Object.keys(this.pending).length > 0;
    }

    enqueue(
        targets: JointTargets,
        immediate = false,
    ): void {
        if (this.disposed) return;

        for (const value of Object.values(targets)) {
            if (!Number.isFinite(value)) {
                throw new Error("Non-finite joint target");
            }
        }

        Object.assign(this.pending, targets);

        this.immediate ||= immediate;

        this.options.onBusy(this.busy);

        this.schedule();
    }

    removePending(joint: string): void {
        delete this.pending[joint];

        if (Object.keys(this.pending).length === 0) {
            this.clearTimer();
            this.immediate = false;
        }

        if (!this.disposed) {
            this.options.onBusy(this.busy);
        }
    }

    private clearTimer(): void {
        if (this.timer !== null) {
            window.clearTimeout(this.timer);
            this.timer = null;
        }
    }

    private schedule(): void {
        if (this.disposed || this.active) return;

        if (Object.keys(this.pending).length === 0) {
            return;
        }

        this.clearTimer();

        const delay = this.immediate
            ? 0
            : Math.max(
                0,
                this.interval
                    - (performance.now() - this.lastSent),
            );

        this.timer = window.setTimeout(() => {
            this.timer = null;
            void this.transmit();
        }, delay);
    }

    private async transmit(): Promise<void> {
        if (this.disposed || this.active) return;

        if (Object.keys(this.pending).length === 0) {
            return;
        }

        const targets = this.pending;

        this.pending = {};
        this.immediate = false;
        this.active = true;
        this.lastSent = performance.now();

        this.options.onBusy(true);

        try {
            await this.options.send(targets);

            if (!this.disposed) {
                this.options.onAccepted(targets);
            }

        } catch (error) {
            if (!this.disposed) {
                this.options.onRejected(targets, error);
            }

        } finally {
            this.active = false;

            if (!this.disposed) {
                this.options.onBusy(this.busy);
                this.schedule();
            }
        }
    }

    dispose(): void {
        this.disposed = true;

        this.clearTimer();

        this.pending = {};
        this.immediate = false;
    }
}
