# Hydraulic Log

Hydraulic Log is a local image workbench for a transparent teaching tank. It reads water height, the visible dry space above the water, an independently photographed scale, and physically marked partition and vent windows. It turns a trial's captured checkpoints into a printable operating card and compares that same card with a separate run. The supplied fixture, all its photographs and its dye activity are synthetic. Measurements describe the educational pictures only.

## Run

Run `./start.sh -d` from this directory and open [Hydraulic Log](http://127.0.0.1:20629/). The Compose project `hydraulicog-229` binds to loopback. Its `water-study` volume keeps each batch, original photo, finding, and review when the container is replaced. `HYDRAULICOG_HOST_PORT` selects a different local port. `docker compose down` retains the volume.

The project uses Python 3.11 and `requirements.lock`. Its Dockerfile uses local `.wheelhouse` wheels when supplied. Running `HYDRAULICOG_BIND=127.0.0.1 HYDRAULICOG_DATA=./data python -m hydraulicog.web` in a matching environment also works. `python3 scripts/smoke.py` exercises the ordinary operations over HTTP after launch.

## Read a teaching batch

1. Open **Open teaching tank**. A separate originally marked exposure shows each simulated checkpoint. In **Calibrate transparent vessel**, read the three painted reference marks and check the independent photographed 65 mm ruler. **Photographed tank and step stamp** reads the actual three groups of dark and light code marks.
2. **Partition and vent window ledger** reads physical water gate and vent indicator colours, distinguishing open, closed, unreadable, and missing. **Photographed opening map** groups the chambers by visible open water gates and lists observed vent handles. It describes one captured state.
3. **Waterline and observed volume** reads three strips through each chamber and shows the observed boundary in native coordinates. **Visible dry headroom** adds an independent dry roof observation and volume estimate. Its dry roof reading identifies visible space.
4. **Photographed filling progress** collects photographs in the physical step order. Open **01 · Layout** and select the next two trial photographs using **Build an observed fill card**. Use **Save finding** and reopen it in **Saved findings**. The operating CSV contains the recorded steps, actions, levels, windows and original hashes.
5. Open **04 · Return A · empty**, use **Receive an independent fill return** and select the actual saved card. Add **05 · Return A · first fill** and **06 · Return A · terminal fill**. Preview or save the result. Return B has the same ending total with different chamber levels. An alternative terminal photo presents a physically obscured vent. These provide ordinary different and pending cases.
6. **Native isolated dye witness** reads only supported pixels at the selected native witness positions. **Compare isolated dye exposure times** reads the same sites across multiple separate captures. **Exact source-pixel crop** saves an original crop between two marked corners with original support intact. The regular photo/measurement tools remain available for focus, reflections, registration and support.

**Saved findings** preserves reviews and exact source links, offers CSV and visual outputs, and reproduces the numeric observations from their inputs. **Exchange** previews and imports supported capture ZIPs and exports evidence from selected findings. Choose both original card and receipt to reproduce a receipt after restoring a package. A field sheet is available as PDF.

## Image and physical conventions

One 8-bit PNG, TIFF, JPEG or WebP frame per image, up to 18 MiB and 1,024 pixels per side / 750,000 pixels total. An optional matching grayscale support file records independently supplied visibility. Photos and masks are saved byte for byte. Three coloured fiducials define a flat affine observation plane. Use a known actual span and an independently visible ruler. The built-in witness palette and standard optical plate define the demonstration convention. Commercial camera materials may need manual lighting, target positions and dimension overrides.

The sample has three rectangular chambers. Current volume is the visible level times that chamber's declared internal width and depth. Values do not extrapolate outside supported observations and do not reconstruct three-dimensional vessel shape. Use **Additional parameters** for `fiducials`, `datum_span_mm`, `floor_y`, `cells`, `ports`, per-photo `captures_by_order` or recorded operator `steps`. A card accepts up to nine consecutive checkpoints. An operating card compares observed waterlines and window indicator states. This educational model covers ambient-pressure simulated water and excludes pressurized devices or real hardware control.

## Source map

- `hydraulicog/bench_geometry.py` registers the original photo and retains supported source coordinates.
- `hydraulicog/observations.py` reads the physical stamp, gate marks, level strips, roof and dye witnesses.
- `hydraulicog/fill_card.py` orders marked captures and builds a retained operating card from observed checkpoints.
- `hydraulicog/receiving.py` reopens the same retained card and compares independent observed checkpoints.
- `hydraulicog/operations.py`, `hydraulicog/web.py` and `static/survey.js` connect the same measurements to the ordinary browser, saved results and exchange.
