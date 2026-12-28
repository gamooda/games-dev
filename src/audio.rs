use anyhow::{Context, Result};
use rodio::buffer::SamplesBuffer;
use rodio::{OutputStream, Sink};

pub struct Audio {
    _stream: OutputStream,
    sink: Sink,
}

impl Audio {
    pub fn new() -> Result<Self> {
        let (stream, handle) =
            OutputStream::try_default().context("Не найдено устройство вывода звука")?;
        let sink = Sink::try_new(&handle).context("Не удалось создать аудиоканал")?;
        Ok(Self { _stream: stream, sink })
    }

    pub fn set_volume(&self, volume: f32) {
        self.sink.set_volume(volume.clamp(0.0, 1.0));
    }

    pub fn footstep(&self) {
        let mut seed = 3917u32;
        let samples = (0..2646)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = ((seed >> 8) as f32 / 16_777_215.0) * 2.0 - 1.0;
                let t = i as f32 / 2646.0;
                let envelope = (1.0 - t).powf(2.4);
                (noise * 0.18 + (t * 190.0).sin() * 0.08) * envelope
            })
            .collect::<Vec<f32>>();
        self.sink.append(SamplesBuffer::new(1, 22_050, samples));
    }

    pub fn landing(&self) {
        let mut seed = 9271u32;
        let samples = (0..6615)
            .map(|i| {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                let noise = ((seed >> 8) as f32 / 16_777_215.0) * 2.0 - 1.0;
                let t = i as f32 / 6615.0;
                let envelope = (1.0 - t).powf(3.0);
                (noise * 0.12 + (t * 48.0 * std::f32::consts::TAU).sin() * 0.24) * envelope
            })
            .collect::<Vec<f32>>();
        self.sink.append(SamplesBuffer::new(1, 22_050, samples));
    }
}
