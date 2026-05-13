from vispy import app, scene
import numpy as np

# =========================
# FORCE BACKEND
# =========================
app.use_app('pyqt5')


class DustHeart:
    def __init__(self):
        self.t = 0.0

    # =========================
    # BIO HEARTBEAT (STRONG)
    # =========================
    def heartbeat(self, t):
        phase = (t % (2*np.pi)) / (2*np.pi)

        if phase < 0.12:
            return phase / 0.12            # very fast squeeze
        elif phase < 0.20:
            return 1.3                     # strong peak
        else:
            x = (phase - 0.20) / 0.80
            return 1.3 * np.exp(-4.0 * x)  # long relax

    # =========================
    # GENERATE HEART PARTICLES
    # =========================
    def generate_heart(self, N=1_200_000, thickness=0.012):
        x = np.random.uniform(-1.4, 1.4, N)
        y = np.random.uniform(-1.3, 1.4, N)
        z = np.random.uniform(-1.3, 1.4, N)
        # trước F
        y += np.random.normal(0, 0.0015, size=y.shape)
        A = 1.0
        Bx = 1.05
        By = 1.35
        Bz = 0.85

        F = (
            (Bx*x**2 + (49/9)*By*y**2 + Bz*z**2 - A)**3
            - 0.85*x**2 * z**3
            - (70/9)*y**2 * z**3
        )

        Fx = 6*x*(x**2 + (49/9)*y**2 + z**2 - 1)**2 - 2*x*z**3
        Fy = (98/9)*y*(x**2 + (49/9)*y**2 + z**2 - 1)**2 - (160/9)*y*z**3
        Fz = (
            6*z*(x**2 + (49/9)*y**2 + z**2 - 1)**2
            - 3*x**2*z**2
            - (80/3)*y**2*z**2
        )

        grad = np.sqrt(Fx**2 + Fy**2 + Fz**2) + 1e-6
        dist = np.abs(F) / grad
        curvature_boost = 1.0 + 0.8 * np.abs(Fz) / grad
        y_soft = 1.0 + 0.8 * np.exp(-np.abs(y) * 3.5)
        keep = dist < thickness * curvature_boost * y_soft



        points = np.column_stack((x[keep], y[keep], z[keep])) * 4.6
        # sau khi tạo points
        y_center = (points[:,1].max() + points[:,1].min()) * 0.5
        points[:,1] -= y_center
        points[:,1] += 0.35


        dist = dist[keep]

        # ===== radial info =====
        r = np.linalg.norm(points, axis=1)
        r_norm = r / r.max()

        # ===== colors (dusty red) =====
        colors = np.zeros((len(points), 4), dtype=np.float32)
        colors[:, 0] = 1.0
        colors[:, 1] = 0.18
        colors[:, 2] = 0.25
        colors[:, 3] = np.clip(1 - dist / thickness, 0.35, 0.9)

        # ===== VERY SMALL PARTICLES =====
        sizes = np.clip(
            0.35 + 0.6 * (1 - r_norm),
            0.2,
            0.8
        ).astype(np.float32)

        print("Particles:", len(points))
        return (
            points.astype(np.float32),
            colors,
            sizes,
            r_norm.astype(np.float32)
        )

    # =========================
    # SCENE SETUP
    # =========================
    def setup(self, points, colors, sizes):
        self.canvas = scene.SceneCanvas(
            bgcolor='black',
            show=True,
            fullscreen=True,
            title='Dust Heart'
        )

        self.view = self.canvas.central_widget.add_view()
        self.view.camera = 'turntable'
        self.view.camera.set_range(x=(-6, 6), y=(-6, 6), z=(-6, 6))
        self.view.camera.azimuth = 0
        self.view.camera.elevation = 0

        self.scatter = scene.visuals.Markers(
            parent=self.view.scene,
            antialias=0
        )

        self.scatter.set_data(
            points,
            face_color=colors,
            size=sizes,
            edge_width=0
        )

        self.canvas.events.key_press.connect(self.on_key_press)


    # =========================
    # ARTISTIC ANIMATION
    # =========================
    def update(self, event):
        self.t += 0.030
        b = self.heartbeat(self.t)

        # ---- STRONG RADIAL WAVE ----
        wave = np.sin(10 * self.r_norm - self.t * 3.0)
        wave = np.clip(wave, 0, 1)

        # ---- AMPLITUDE (WIDE & STRONG) ----
        amp = (1.2 - self.r_norm)**2.2
        scale = 1.0 + 0.28 * b * amp * (0.6 + 0.8 * wave)

        # ---- MICRO DUST MOTION ----
        dust = np.random.normal(0, 0.012, self.points.shape)

        new_pos = self.points * scale[:, None] + dust

        # ---- PARTICLE BURST ON PEAK ----
        if b > 1.1:
            pick = np.random.choice(
                self.edge_ids,
                size=len(self.edge_ids)//35,
                replace=False
            )
            new_pos[pick] += np.random.normal(0, 0.22, (len(pick), 3))

        self.scatter.set_data(
            new_pos,
            face_color=self.colors,
            size=2,  #self.sizes,
            edge_width=0
        )

    # =========================
    # RUN
    # =========================
    def run(self):
        (
            self.points,
            self.colors,
            self.sizes,
            self.r_norm
        ) = self.generate_heart(
            N=1_500_000,
            thickness=0.015
        )

        # edge particles
        self.edge_ids = np.where(self.r_norm > 0.88)[0]

        self.setup(self.points, self.colors, self.sizes)

        timer = app.Timer(interval=1/60, connect=self.update, start=True)
        app.run()

    def on_key_press(self, event):
        if event.key in ('Escape', 'Q'):
            print("Exit requested")
            self.canvas.close()
            app.quit()

if __name__ == '__main__':
    DustHeart().run()