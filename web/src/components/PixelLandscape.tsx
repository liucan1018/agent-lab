/** 原创像素场景。所有坐标使用同一像素网格，两套配色共用轮廓。 */
export function PixelLandscape() {
  return (
    <svg className="landscape" viewBox="0 0 208 58" shapeRendering="crispEdges" aria-hidden="true">
      <defs>
        <path id="pine" d="M4 0h1v2h1v2h1v2H6v1h2v2H7v1h2v2H5v3H4v-3H0v-2h2V9H1V7h2V6H2V4h1V2h1z" />
        <path id="cloud" d="M0 5h3V3h5V1h3V0h6v2h2v2h5v1h3v1H0z" />
        <path id="spark" d="M2 0h1v2h2v1H3v2H2V3H0V2h2z" />
        <path id="grass" d="M0 1h1v1h1V0h1v2h1V1h1v1H4v1H1V2H0z" />
      </defs>
      <g fill="var(--cloud)">
        <use href="#cloud" x="28" y="15" />
        <use href="#cloud" x="144" y="8" />
        <path d="M9 28h4v-2h7v2h5v1H9zm165-7h4v-2h5v-1h4v2h3v1h3v1h-19z" />
      </g>
      <path
        fill="var(--sun)"
        d="M138 16h7v1h2v2h2v3h1v6h-1v3h-2v2h-3v1h-6v-1h-3v-2h-2v-3h-1v-6h1v-3h2v-2h3z"
      />
      <g fill="var(--far)">
        <path d="M6 45h6v-2h6v-3h6v-2h6v-2h4v-2h5v-3h5v-2h4v2h4v3h5v2h4v-3h4v-3h3v-2h3v-2h5v3h4v3h4v4h6v10H6z" />
        <path d="M117 43v-9h7v-3h5v-3h4v-2h4v2h3v2h4v3h6v-2h3v-2h4v-3h6v2h4v3h4v3h5v3h5v2h6v3h6v2z" />
      </g>
      <g fill="var(--near)">
        <path d="M1 46h11v-1h12v-2h7v-2h10v-2h6v-2h8v-2h9v2h7v2h6v2h10v7H20v-1H1zm120 1v-8h8v2h5v-2h7v-3h5v-2h4v-2h6v2h4v2h4v2h7v2h7v2h8v2h5v1h12v1h-25v2z" />
        <use href="#pine" x="31" y="32" />
        <use href="#pine" x="164" y="29" />
        <use href="#pine" transform="translate(174 35) scale(.7)" />
        <use href="#pine" transform="translate(21 37) scale(.6)" />
      </g>
      <g fill="var(--trees)">
        <use href="#pine" x="44" y="31" />
        <use href="#pine" transform="translate(51 26) scale(1.45)" />
        <use href="#pine" transform="translate(64 36) scale(.8)" />
        <use href="#pine" transform="translate(143 28) scale(1.35)" />
        <use href="#pine" x="155" y="33" />
        <path d="M22 48h17v-2h13v-2h6v-1h6v2h6v-2h8v5H61v2H40v-1H22zm109 0v-5h6v2h9v-1h8v1h7v2h15v1h10v1h-32v1h-18v-2z" />
      </g>
      <path
        fill="var(--ground)"
        d="M33 50h23v-1h15v-2h13v-1h46v2h16v1h13v1h17v1h-19v1h-32v1H76v-1H49v-1H33zM58 54h14v1H58zm78 0h12v1h-12z"
      />
      <g fill="var(--blades)">
        <use href="#grass" x="72" y="46" />
        <use href="#grass" x="132" y="46" />
        <use href="#grass" x="39" y="46" />
        <use href="#grass" x="160" y="47" />
        <path d="M21 51h6v1h-6zm27 2h5v1h-5zm31 1h5v1h-5zm51-3h4v1h-4zm28 2h6v1h-6zm26-3h6v1h-6z" />
      </g>
      <g fill="#ff9450">
        <use href="#spark" x="72" y="13" />
        <use href="#spark" x="124" y="6" />
        <path d="M63 46h2v2h-2zm5-2h2v2h-2zm72 4h2v2h-2zm12-2h2v2h-2z" />
      </g>
      <path
        fill="var(--bird)"
        d="M54 9h2v1h2v1h1v-1h2V9h2v1h-2v1h-2v1h-2v-1h-1v-1h-2zm10-4h2v1h2V5h2v1h-2v1h-2V6h-2zm87 12h2v1h2v-1h2v1h-2v1h-2v-1h-2z"
      />
      <g fill="#372d2a">
        <path fill="#493727" opacity=".17" d="M78 51h8v-1h39v1h5v2H78zm12 2h30v1H90z" />
        <path d="M100 3h6v1h1v5h-1v1h-2v4h-2v-4h-2V9h-1V4h1z" />
        <path fill="#fa6c31" d="M101 5h4v3h-4z" />
        <path fill="#ffe6a5" d="M101 5h2v1h-2z" />
        <path d="M89 12h28v2h3v3h2v6h3v2h1v9h-2v2h-3v2h-2v2h-5v2h3v7h-3v2H88v-1h-5v-2h-1v-6h2v-2h5v-1h-3v-3h-4v-2h-2v-9h1v-2h3v-6h2v-3h3z" />
        <path
          fill="#d9491d"
          d="M82 25h4v9h-4zm38 0h4v9h-4zM86 18h2v-2h3v-2h24v2h3v2h2v17h-2v2h-2v1H90v-1h-2v-2h-2z"
        />
        <path fill="#fb702e" d="M86 18h2v-2h2v-2h25v2h2v2h1v17h-2v1H89v-2h-3zM82 25h2v6h-2zm40 0h2v6h-2z" />
        <path fill="#ffae58" d="M88 17h2v-2h24v1H91v2h-3zm-1 2h1v8h-1z" />
        <path fill="#422c24" d="M91 22h2v-2h21v2h2v11h-2v2H93v-2h-2z" />
        <path fill="#262631" d="M93 23h2v-1h18v1h2v8h-2v2H94v-1h-1z" />
        <path className="eyes" fill="#fff4cf" d="M97 25h3v5h-3zm11 0h3v5h-3z" />
        <path fill="#fc8a52" d="M94 30h3v1h-3zm17 0h3v1h-3z" />
        <path fill="#fe702e" d="M86 42h5v-2h18v9H86v-1h-2v-4h2z" />
        <path fill="#ffb45f" d="M85 44h2v-1h3v2h-5zM93 41h3v4h-3z" />
        <path d="M90 47h10l-2-11h27v6h-1v5h-1v5H90z" />
        <path fill="#73717a" d="M100 38h23v4h-1v5h-1v2h-19v-3h-1v-5h-1z" />
        <path fill="#b0afac" d="M100 38h23v1h-22v2h-1zm-8 11h9v1h-9z" />
        <path fill="#fff6de" d="M109 41h1v1h1v1h1v1h-1v1h-1v1h-1v-2h1v-1h-1zm3 4h4v1h-4z" />
      </g>
    </svg>
  );
}
