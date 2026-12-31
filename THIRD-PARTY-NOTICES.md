# Third-Party Notices

Bloodshot is released under the MIT License (see [LICENSE](LICENSE)). It also includes or derives from the following third-party works.

## Bundled Fonts (`assets/fonts/`)

The four fonts under `assets/fonts/` (used by engine unit tests, headless rendering, `tools/frames/`, and example films) are licensed under the **SIL Open Font License, Version 1.1** (reproduced verbatim below).

- **Anton** (`assets/fonts/anton.ttf`)
  `Copyright 2020 The Anton Project Authors (https://github.com/googlefonts/AntonFont.git)`
  License: SIL Open Font License 1.1 (no Reserved Font Name declared).
- **IBM Plex Mono** (`assets/fonts/ibm-plex-mono-400.ttf`)
  `Copyright © 2017 IBM Corp. with Reserved Font Name "Plex"`
  Source: unmodified `IBMPlexMono-Regular.ttf` from the official IBM Plex release (`IBM/plex` tag `@ibm/plex-mono@2.5.0`).
  License: SIL Open Font License 1.1 (Reserved Font Name: `"Plex"`).
- **OpenMono** (`assets/fonts/openmono-brand-700.ttf`, `assets/fonts/openmono-kinky-400.ttf`)
  `Copyright 2015-2026, Renzhi Li (aka. Belleve Invis, belleve@typeof.net). Copyright 2025, Ahmed Hatem (https://github.com/ahatem). Copyright 2026, Anomaly.`
  License: SIL Open Font License 1.1.

## Lunar Data (`assets/lroc-orbit.png`, `assets/lola-orbit.png`)

Derived from [NASA's CGI Moon Kit](https://svs.gsfc.nasa.gov/4720/) by Ernie Wright, NASA's Scientific Visualization Studio.
Credit: Lunar Reconnaissance Orbiter — LROC (NASA/GSFC/Arizona State University) and LOLA (NASA/GSFC/MIT).
See `assets/lroc-lola.md` for processing details and the source page above for attribution and usage terms (note that LROC color mosaic contributions include Arizona State University and LOLA contributions include MIT alongside NASA/GSFC).

## LTC Sheen Lookup Table (`src/mac/shaders/pathtrace_fuzz.metal.inc`, `src/linux/trace/fuzz.h`, `src/linux/trace/gpu/fuzz.wgsl.inc`)

The 32×32×3 linearly transformed cosine (LTC) sheen lookup table (`aInv`, `bInv`, `R = E_fuzz`) is derived from `fitting/python/data/ltc_table_sheen_volume.cpp` in [`tizian/ltc-sheen`](https://github.com/tizian/ltc-sheen/tree/92624114a8ffc433389256f79a10332e54ba17f6) (commit `92624114a8ffc433389256f79a10332e54ba17f6`), accompanying *"Practical Multiple-Scattering Sheen Using Linearly Transformed Cosines"* by Tizian Zeltner, Brent Burley, and Matt Jen-Yuan Chiang (SIGGRAPH 2022).
License: **Apache License, Version 2.0** (reproduced verbatim below from the upstream `LICENSE` at that commit).

## Approximate Mie Scattering Phase Function (`src/mac/shaders/pathtrace_aether_trace_phase.metal.inc`)

The analytic Henyey–Greenstein + Draine approximate Mie scattering phase function for water droplets (fog, clouds, and steam) in `src/mac/shaders/pathtrace_aether_trace_phase.metal.inc` (`ae_hg_draine_params`, `ae_eval_draine_norm`, `ae_sample_draine_cos`; also referenced in `src/mac/shaders/pathtrace_aether_sim.metal.inc`) is adapted from Jendersie and d'Eon (2023), SIGGRAPH 2023 Talks.
License: **MIT License** (reproduced below).

## Physika Deformable Simulation Adaptations (`voyager-so/physika`)

The following files adapt algorithms or curated reference tables from [`voyager-so/physika`](https://github.com/voyager-so/physika/tree/8afe8689e6494778b46c5f6d72001c03178362d1) (commit `8afe8689e6494778b46c5f6d72001c03178362d1`, strictly from `cloth/` and `engine/`):

- `src/sim/avbd/barrier.blood` and `src/sim/avbd/self_contact.blood`: the closed-form `C^1` landing-brake potential (`brake_energy`, `brake_deriv`, `brake_hess`), its critical-damping scaling, and the `u < 0.1` adaptive barrier hardening ratio (`barrier_deriv(u) / barrier_deriv(0.2)`), adapted from `cloth/src/solver.cpp`.
- `src/sim/avbd/bdf2.blood`: the opt-in variable-step BDF2 share `w^2 / (1 + 2 w)`, shock-capturing acceleration limiter, and contact-zeroed inertial target fallback, adapted from `cloth/src/solver.cpp`.
- `src/sim/avbd/chamber.blood`: the closed-shell half-edge orientation check, divergence-theorem anchored signed volume, isothermal ideal-gas potential, and hydrostatic liquid-filling potential, adapted from `cloth/src/solver.cpp`.
- `src/sim/avbd/cst.blood`: the hyperbolic Kawabata KES-FB1 `LT` tensile crimp and exponential compression buckling curve parameterizations, adapted from `cloth/src/solver.cpp`.
- `src/sim/avbd/report.blood`: the residual correction-speed stopping criterion, `AvbdStepReport` receipt shape, and area-weighted median Peirce (1930) bending-length subdivision rule, adapted from `cloth/src/solver.cpp`, `cloth/include/physika_cloth.h`, and `cloth/src/api.cpp`.
- `src/sim/avbd/seam.blood`: the `C^1` Huber pull-force cap and its quadratic secant majorizer (`max_force / z`), the PSD-projected bilateral strut Hessian (`max(0, f / l)`), and single-most-overloaded sequential seam ripping (Rots 2001 sequentially linear analysis), adapted from `cloth/src/part.h` and `cloth/src/solver.cpp`.
- `src/sim/contact/predicates.blood`, `src/sim/contact/bvh.blood`, and `src/sim/contact/ccd.blood`: the grow-expansion `orient3d` and SoS segment/triangle crossing structure (adapted from `cloth/src/tangle.h`), the depth-first skip-link median-split refittable AABB BVH (`Box`, `Tree`), and the degenerate-safe closest-point checks and linear separating-plane certification (adapted from `cloth/src/near.h`).
- `src/sim/contact/untangle.blood` and `src/sim/contact/mesh_collider.blood`: the intersection-cut representation, grazing-angle damping (`calm`), exact endpoint derivative (`pull`), and alternating-projection pinch feasibility (adapted from `cloth/src/tangle.h` and `cloth/src/solver.cpp`), and the deforming kinematic surface-collider framing and swept-AABB BVH refit (adapted from `cloth/src/shell.h` and `cloth/src/near.h`).
- `src/sim/fracture/ejecta.blood`: energy-budgeted impact cratering (affordable crater radius, chip count, and new-surface fracture work `G_c * A_new`) and momentum-verified fracture ejecta velocity assignment with a strict kinetic-energy ceiling, adapted from `engine/solvers/fracture/cut.cpp` and `engine/solvers/rigid/impact.cpp`.
- `src/sim/hair/block6.blood`, `src/sim/hair/strand.blood`, `src/sim/hair/groom.blood`, `src/sim/hair/volume.blood`, and `src/sim/hair/volume_grid.blood`: the implicit Cosserat discrete-elastic-rod 6x6 saddle-point block-tridiagonal Newton sweep (with `2 tan(theta/2)` Darboux curvature, second-order Hessian stabilization, axial-tension stiffening, and Aitken relaxation), twist-free parallel-transport frames and sag-free groom-hold rest-curvature preload, nominal Cox thin-fibre drag constant, substep root interpolation, implicit linearized contact-plane penalty with Coulomb friction, and the Eulerian hair-hair volume grid (trilinear segment-spot deposition, 27-cell `1-2-1` smoothing, CFL-capped Van Wyk specific pressure, implicit inter-strand friction and `cling` coupling, root-spacing cell-size heuristic, and hair-air entrainment blend), adapted from `cloth/src/hair/strand.h`, `cloth/src/hair/groom.h`, `cloth/src/hair/groomed.h`, and `cloth/src/hair/stages.h`.
- `src/sim/rigid/glue_equilibrium.blood`: the 6x6 block-LDL^T static equilibrium solver with minimum-degree static condensation, pivot-level Tikhonov pinning, and primal-dual Douglas-Rachford/ADMM Coulomb-cone support balancing for glued fracture assemblies, adapted from `engine/solvers/fracture/equilibrium.h` and `engine/solvers/fracture/glue.cpp`.
- `src/sim/rigid/squeeze.blood`: the `SqueezeGraph` opposing-bearing recoil exchange criterion, guided-body coupling rule, logarithmic iteration-budget estimate, and common-pressure-mode impulse transmission formula, adapted from `engine/solvers/rigid/stack.h`.
- `src/sim/rigid/stack.blood`: the adaptive stack-depth velocity iteration budget, surface-speed convergence early-out criterion, and thin-sheet 20-iteration floor, adapted from `engine/solvers/rigid/stack.h` and `engine/solvers/rigid/iterations.h`.
- `src/sim/solid/energy.blood` and `src/sim/solid/solver.blood`: the mean-dilatation (F-bar / B-bar) hyperelastic Neo-Hookean Q1 hex energy with `C^2` convex `j < 0.01` inversion continuation, exact analytic nodal gradients, PSD-projected `3x3`-block cell Hessians, affine-invariant cut-cell empty-octant stabilizer, node-to-cell CSR indexing, quadrature-lumped nodal mass, and coupled incremental-potential solver contract, adapted from `cloth/src/inside.h`.
- `src/sim/solid/fcm.blood`: the centered Cartesian FCM grid, 4x4x4 sub-voxel octant quadrature, skin-cut virtual-node splitting, face-corner union-find, and inward-nudged trilinear skin binding (adapted from `cloth/src/solid.h`), and the trilinear quadrature-lumped nodal mass (adapted from `cloth/src/inside.h`).
- `src/sim/solid/lids.blood`: the open-mesh coincident-rim welding, 2-manifold island orientation, edge-length-weighted centroid-fan hole capping, and mean generalized winding-number solid classification (`0.78` threshold), adapted from `cloth/src/lids.h`.
- `src/sim/xpbd/presets.blood`: curated measured SI `ClothMaterial` (`cotton`, `jersey`) and keratin `RodMaterial` fibre reference table values, adapted from `cloth/` (with the underlying published sources cited on each preset).
- `src/sim/xpbd/plastic.blood`: the `C = F^T F` elastic certification bound, deviatoric log-strain (Hencky) tetrahedral plasticity return map, and post-rounding binary32 rest-metric determinant guard, adapted from `engine/solvers/deformable/solid_plastic.h`.

Upstream `cloth/` and `engine/` are dual-licensed under `MIT OR Apache-2.0`; Bloodshot elects the **MIT License** (reproduced verbatim below from `cloth/LICENSE-MIT` and `engine/LICENSE-MIT` at that commit):

```text
MIT License

Copyright (c) 2026 Nullframe, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Bundled FFmpeg Shared Libraries (Linux x86-64 release archive)

Prebuilt Linux x86-64 release tarballs (`bloodshot-<version>-linux-x64.tar.gz`) bundle five dynamically linked **FFmpeg 8.1.3** shared libraries under `lib/` (with `DT_RUNPATH` set to `$ORIGIN`, resolved by `bloodshot` via `$ORIGIN/lib:$ORIGIN/../lib/bloodshot`; not stored in this source repository):

- `libavcodec.so.62`
- `libavformat.so.62`
- `libavutil.so.60`
- `libswresample.so.6`
- `libswscale.so.9`

Source build: [`FFmpeg-Builds/FFmpeg-Builds`](https://github.com/FFmpeg-Builds/FFmpeg-Builds) release `autobuild-2026-11-30-12-45` (`ffmpeg-n8.1.3-1018-g945159fc5b-linux64-lgpl-shared-8.1.tar.xz`).
License: **GNU Lesser General Public License, Version 3.0 (LGPL-3.0)**. The full license text is distributed alongside the archive as `FFmpeg-LICENSE.txt` (installed to `${XDG_DATA_HOME:-$HOME/.local/share}/bloodshot/FFmpeg-LICENSE.txt` by the direct installer and `bloodshot update`, or `/usr/share/licenses/bloodshot-bin/FFmpeg-LICENSE.txt` by the AUR package). Because the libraries are dynamically linked, users may inspect or replace them with compatible LGPL-3.0 builds.

---

## GLU Tessellator (Linux x86-64 release binary)

Prebuilt Linux x86-64 `bloodshot` binaries statically link the polygon tessellator from Mesa's [libGLU](https://gitlab.freedesktop.org/mesa/glu), and carry this notice in the binary.
Copyright (C) 1991-2000 Silicon Graphics, Inc. All Rights Reserved.
License: **SGI Free Software License B, Version 2.0** (<http://oss.sgi.com/projects/FreeB/>).

---

## SIL Open Font License, Version 1.1

```text
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded, 
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```

---

## Apache License, Version 2.0

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

---

## MIT License

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
