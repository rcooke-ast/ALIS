# Components

How to build the model's absorption: ions, systems and components, their parameters, and
the links between them.

A **component** is one absorbing cloud of a system: one redshift, one Doppler
parameter and one temperature, shared by its lines, and a column density for each
ion. The tab takes a project with snips and continua to a model ready to fit.

```{image} /_static/screenshots/first-fit-components.png
:alt: The Components tab: the systems and their ions at the left, a panel of O I 1302 with its component's tick, and the component's card with its z, b, temperature and column densities.
```

## Choose an ion

At the left, each system lists its ions, the primary system first, with what each
has ("O I · 1 snip · 1 comp."). An isotope sits with its element. **Previous ion**
and **Next ion** (↑ and ↓) step through them. **Add ion…** opens Add an ion to
*system*, which lists first the ions with a transition inside a snip; **Add
system…** adds a system by its redshift.

The panels show one snip each that holds a transition of the ion, against velocity,
with the data and ALIS's model divided by the continuum, the fit regions, and the
residuals below. A tick at the top marks each component. Other systems' lines are
drawn grey.

## Add a component

Press **+ Add component**, then click in a panel at the component's velocity. It
gets a line for every ion of the system, sharing z, b and T, with each ion's column
density first guessed from the data. A click elsewhere selects the component
nearest in velocity, and Esc clears the selection.

## Drag a component

A drag moves the component nearest where it starts, by how far the pointer moves:

- above the continuum, near the ticks: its redshift;
- below the continuum: down for a larger column density, and sideways for a wider
  line. Hold N to change the column density alone, or B to change b alone.

ALIS's model follows the drag, and the model file changes once, when it ends. A drag
stops at the parameter's limits.

## The cards

Each component has a card, in order of velocity:

- **z and b**, each with its state: ● free, ■ fixed, ⛓ tied to another value, ƒ
  computed by a link. A click on the state offers Free, Fixed, Tie to (another
  value) or Untie, Limits… and Clear limits. Any value can be typed.
- **T**, the temperature, with its mode: 0 K, 100 K or 10⁴ K fixed, Fixed at… (any
  value), T free, or Pure thermal (b_turb 0, T free).
- **log N** of each ion the component is in.
- **Included ions** and **Excluded ions**: a click on an ion excludes the component
  from it (its line is commented out of the model) or includes it again.
- **Use best fit** copies the shown run's best fit of the component into the model.
- **Blind…** hides the component's values until the model is unblinded.
- **✕** removes the component, after listing every line it deletes.

## Blends and the Lyα forest

**Add interloper…** (or a right-click in a panel) offers, at that wavelength, a line
of the Lyα forest, or a component of another system whose transition falls there.
The Lyα forest's lines are a group of their own at the end of the list, each with a
card like a component's, adjusted in the same way.

## Links and labels

Two values share one label to be tied, and a **link** computes one value from
others: a ratio of column densities, for example. Links are written in the `.mod`
panel's `link` block (see [The model file](../fitting/model-file.md)). The tab shows
what a link computes, ƒ on the card, and does not let a drag or a card change it.

**Renumber labels…**, under the list, puts a system's labels in order of redshift
(`za1`, `za2`, …).

## More on this tab

- A fit opened from a `.mod` file whose lines should share a parameter (an ion's z
  not tied to its component's, for example) gets a notice above the panels, with a
  one-click fix or Keep as imported.
- The tab and the `.mod` panel follow each other: a component selected here
  highlights its lines, and the cursor on a line selects its component.
- **Keys…**, at the right of the tabs, lists every key and gesture of the tab.

% Sources: WF §4.3 ("Building the model: the Components tab");
% alis/dashboard/qt/components.py; alis/dashboard/components.py, profile.py and
% model.py; alis/dashboard/actions.py (the tab's actions).
